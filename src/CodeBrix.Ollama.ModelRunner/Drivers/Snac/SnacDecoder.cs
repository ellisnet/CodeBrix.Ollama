using System;
using System.Collections.Generic;
using System.Threading;
using System.Threading.Tasks;

namespace CodeBrix.Ollama.ModelRunner; //was previously: hubertsiuzdak/snac snac/snac.py@8f79a718 (SNAC.decode, as an exported graph);

/// <summary>
/// The decoder half of a SNAC neural audio codec, exported to ONNX and run on the managed interpreter: codes
/// in, one channel of audio out, with the noise the codec draws at inference filled from a seed.
/// </summary>
/// <remarks>
/// <para>
/// IT IS <c>SNAC.decode</c>, the publisher's <c>quantizer.from_codes(codes)</c> followed by
/// <c>decoder(z_q)</c>, as the exported graph computes it; nothing here trims, pads, normalizes or clips. What
/// a model built ON the codec does around that - Maya1's dropping of the first frame's worth of samples, say
/// - belongs to that model's driver.
/// </para>
/// <para>
/// THE NOISE. SNAC's <c>NoiseBlock</c> adds Gaussian noise, scaled by a learned projection of the signal,
/// after every upsampling block, and it does so at inference too - so the publisher's decoder writes slightly
/// different audio for the same codes on every call. The exported graph takes that noise as inputs, and this
/// class fills them from <see cref="SpeechNoise"/> started from the seed it is given, so a seed reproduces the
/// waveform. Leaving the noise out would be a small but real departure from the published model.
/// </para>
/// </remarks>
internal sealed class SnacDecoder : IDisposable, IAsyncDisposable
{
    private readonly IOnnxModel graph;

    private SnacDecoder(SnacDecoderBundle bundle, IOnnxModel graph)
    {
        Bundle = bundle;
        this.graph = graph;
    }

    /// <summary>What the bundle says about the graph.</summary>
    internal SnacDecoderBundle Bundle { get; }

    /// <summary>The options the graph was loaded with, with every default resolved.</summary>
    internal OnnxRunnerOptions Options => graph.Options;

    /// <summary>Loads a decoder out of a set of (logical file name to path) pairs.</summary>
    /// <param name="files">The bundle's files: <c>snac_decoder.json</c> and the graph it names.</param>
    /// <param name="options">How the graph is loaded and run, or <see langword="null"/> for the defaults.</param>
    /// <param name="cancellationToken">A token to cancel the load.</param>
    /// <returns>The decoder.</returns>
    /// <exception cref="ModelLoadException">The metadata is missing or unusable, or the graph is not the one it describes.</exception>
    internal static async Task<SnacDecoder> LoadFromFilesAsync(
        IReadOnlyDictionary<string, string> files, OnnxRunnerOptions options, CancellationToken cancellationToken)
    {
        SnacDecoderBundle bundle = await SnacDecoderBundle.FromFilesAsync(files, cancellationToken).ConfigureAwait(false);
        IOnnxModel graph = await OnnxModel.LoadFromFilesAsync(files, bundle.GraphFileName, options, cancellationToken)
            .ConfigureAwait(false);
        return Wrap(bundle, graph);
    }

    /// <summary>Loads a decoder out of a bundle directory.</summary>
    /// <param name="directory">The directory holding <c>snac_decoder.json</c> and the graph it names.</param>
    /// <param name="options">How the graph is loaded and run, or <see langword="null"/> for the defaults.</param>
    /// <param name="cancellationToken">A token to cancel the load.</param>
    /// <returns>The decoder.</returns>
    /// <exception cref="ModelLoadException">The metadata is missing or unusable, or the graph is not the one it describes.</exception>
    internal static async Task<SnacDecoder> LoadFromDirectoryAsync(
        string directory, OnnxRunnerOptions options, CancellationToken cancellationToken)
    {
        SnacDecoderBundle bundle = await SnacDecoderBundle.FromDirectoryAsync(directory, cancellationToken).ConfigureAwait(false);
        IOnnxModel graph = await OnnxModel.LoadFromDirectoryAsync(directory, bundle.GraphFileName, options, cancellationToken)
            .ConfigureAwait(false);
        return Wrap(bundle, graph);
    }

    /// <summary>Wraps a graph already loaded, after holding it to its metadata.</summary>
    /// <param name="bundle">The metadata.</param>
    /// <param name="graph">The graph, which the decoder takes ownership of - and disposes if it is refused.</param>
    /// <returns>The decoder.</returns>
    /// <exception cref="ModelLoadException">The graph is not the one the metadata describes.</exception>
    internal static SnacDecoder Wrap(SnacDecoderBundle bundle, IOnnxModel graph)
    {
        try
        {
            bundle.CheckGraph(graph.Metadata);
            return new SnacDecoder(bundle, graph);
        }
        catch
        {
            graph.Dispose();
            throw;
        }
    }

    /// <summary>Decodes codes into audio.</summary>
    /// <param name="codes">One array per quantizer, coarsest first, each <c>length_per_t0 * T0</c> long.</param>
    /// <param name="noiseSeed">The seed the noise is drawn from.</param>
    /// <param name="cancellationToken">A token to cancel the run, honoured between graph nodes.</param>
    /// <returns>The audio: one channel, <c>AudioPerT0 * T0</c> samples at <see cref="SnacDecoderBundle.SamplingRate"/>.</returns>
    /// <exception cref="ArgumentException">The codes are the wrong shape.</exception>
    /// <exception cref="ArgumentOutOfRangeException">A code is outside its codebook.</exception>
    /// <exception cref="InferenceException">The graph could not be run, or wrote something other than the audio it promises.</exception>
    internal async Task<float[]> DecodeAsync(
        IReadOnlyList<long[]> codes, ulong noiseSeed, CancellationToken cancellationToken)
    {
        (Dictionary<string, OnnxTensor> inputs, long t0) = Bundle.BuildInputs(codes, new SpeechNoise(noiseSeed));

        IReadOnlyDictionary<string, OnnxTensor> outputs =
            await graph.RunAsync(inputs, cancellationToken).ConfigureAwait(false);

        if (!outputs.TryGetValue(Bundle.AudioOutputName, out OnnxTensor audio) || audio.Floats == null)
        {
            throw new InferenceException(
                $"The SNAC decoder graph produced no float output '{Bundle.AudioOutputName}'.");
        }

        long expected = checked(t0 * Bundle.AudioPerT0);
        if (audio.Count != expected)
        {
            throw new InferenceException(
                $"The SNAC decoder graph wrote {audio.Count} samples for {t0} coarse codes; its metadata promises {expected}.");
        }

        return audio.Floats;
    }

    /// <summary>Releases the graph's weights.</summary>
    public void Dispose() => graph.Dispose();

    /// <summary>Releases the graph's weights.</summary>
    /// <returns>A task that completes when they are released.</returns>
    public ValueTask DisposeAsync() => graph.DisposeAsync();
}
