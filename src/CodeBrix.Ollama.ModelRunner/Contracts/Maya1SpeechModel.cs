using System;
using System.Collections.Generic;
using System.Threading;
using System.Threading.Tasks;
using CodeBrix.Ollama.Core;

namespace CodeBrix.Ollama.ModelRunner;

/// <summary>
/// The entry point for Maya1, a 3B text-to-speech model that speaks English in a voice described in plain
/// words: loads its GGUF language model and the SNAC audio codec it writes codes for into an
/// <see cref="ISpeechModel"/>.
/// </summary>
/// <remarks>
/// <para>
/// TWO PIECES, BOTH LOCAL FILES. Maya1 is a Llama-architecture language model that writes audio codes - seven
/// per 85 ms frame - and those codes are turned into a 24 kHz waveform by the decoder of SNAC
/// (<c>hubertsiuzdak/snac_24khz</c>). The language model runs as a GGUF on the native engine; the codec runs
/// as an exported ONNX graph on the managed interpreter. Neither is fetched by this package: the GGUF comes
/// from CodeBrix.Ollama.ModelManager's checkpoint conversion (or any converter that writes the same file),
/// and the codec from its managed SNAC export, a bundle of <c>snac_decoder.onnx</c> and the
/// <c>snac_decoder.json</c> that describes it.
/// </para>
/// <para>
/// WHAT IT DOES IS THE MODEL CARD'S REFERENCE INFERENCE. The prompt is framed with the card's own tokens; the
/// sampling is the card's - temperature 0.4, top-p 0.9, top-k 50, a 1.1 repetition penalty over the whole
/// prompt and output, at most 2048 and at least 28 new tokens, stopping only on end-of-speech - in
/// transformers' order; the codes are unpacked from frames of seven exactly as the card unpacks them; the codec
/// adds its noise, drawn from the request's seed; and the first 2048 samples are dropped, as the card's batch
/// path drops them. The result is mono float audio at 24,000 samples a second.
/// </para>
/// <para>
/// LOADING CHECKS BOTH PIECES. A GGUF whose vocabulary is not Maya1's - 156,960 tokens, with its speech
/// control tokens and expressive tags where the card puts them - and a codec bundle that is not the 24 kHz
/// SNAC decoder this model writes codes for are each refused with <see cref="ModelLoadException"/>, naming
/// what was found.
/// </para>
/// <para>
/// LONG TEXT. One call writes at most <see cref="DefaultMaxNewTokens"/> tokens, about 24.8 seconds of audio,
/// and the model was trained on clips of one to fourteen seconds. Split long text at sentence boundaries into
/// pieces of about thirty words, synthesize each with the same voice description, and join the samples; a
/// piece that reached the limit comes back with <see cref="SpeechResult.IsTruncated"/> set.
/// </para>
/// </remarks>
public static class Maya1SpeechModel
{
    /// <summary>The model's kind, as <see cref="SpeechModelMetadata.Kind"/> reports it.</summary>
    public const string Kind = "maya1";

    /// <summary>The sample frames per second of everything it writes: SNAC 24 kHz's.</summary>
    public const int SampleRate = 24000;

    /// <summary>The model card's own example description, used when a request gives none.</summary>
    public const string DefaultVoiceDescription =
        "Realistic male voice in the 30s age with american accent. Normal pitch, warm timbre, conversational pacing.";

    /// <summary>The card's sampling temperature.</summary>
    public const float DefaultTemperature = 0.4f;

    /// <summary>The card's top-p.</summary>
    public const float DefaultTopP = 0.9f;

    /// <summary>The card's top-k: transformers' own default, which the card's call does not override.</summary>
    public const int DefaultTopK = 50;

    /// <summary>The card's repetition penalty, applied once to every distinct token of the prompt and the output so far.</summary>
    public const float DefaultRepetitionPenalty = 1.1f;

    /// <summary>The card's token limit: 292 frames, about 24.8 seconds of audio.</summary>
    public const int DefaultMaxNewTokens = 2048;

    /// <summary>The card's minimum: four frames, before which end-of-speech cannot be written.</summary>
    public const int DefaultMinNewTokens = 28;

    /// <summary>
    /// Loads Maya1 out of its GGUF file and a SNAC codec bundle held as (logical file name to path) pairs -
    /// the blobs of a content-addressed store, for instance.
    /// </summary>
    /// <param name="modelPath">The Maya1 GGUF file.</param>
    /// <param name="snacFiles">
    /// The codec bundle's files, the publisher's name for each against the path it is really at:
    /// <c>snac_decoder.json</c> and the graph it names.
    /// </param>
    /// <param name="options">How to load the two, or <see langword="null"/> for the defaults.</param>
    /// <param name="cancellationToken">A token to cancel the load.</param>
    /// <returns>The model. Dispose it to release both.</returns>
    /// <exception cref="ArgumentException"><paramref name="modelPath"/> is not set, or an option is out of range.</exception>
    /// <exception cref="ArgumentNullException"><paramref name="snacFiles"/> is <see langword="null"/>.</exception>
    /// <exception cref="ModelLoadException">
    /// Either file is missing or unreadable, the GGUF is not Maya1, or the codec is not the 24 kHz SNAC decoder.
    /// </exception>
    /// <exception cref="NativeLibraryException">The native engine could not be loaded.</exception>
    public static Task<ISpeechModel> LoadFromFilesAsync(
        string modelPath,
        IReadOnlyDictionary<string, string> snacFiles,
        Maya1Options options = null,
        CancellationToken cancellationToken = default)
    {
        RequireCoreContract();
        if (string.IsNullOrWhiteSpace(modelPath)) throw new ArgumentException("The Maya1 GGUF file's path is required.", nameof(modelPath));
        if (snacFiles == null) throw new ArgumentNullException(nameof(snacFiles));

        Maya1Options settings = Copy(options);
        return Maya1SpeechDriver.LoadAsync(
            modelPath,
            token => SnacDecoder.LoadFromFilesAsync(snacFiles, settings.SnacOptions, token),
            settings,
            cancellationToken);
    }

    /// <summary>
    /// Loads Maya1 out of its GGUF file and a SNAC codec bundle laid out as a directory.
    /// </summary>
    /// <param name="modelPath">The Maya1 GGUF file.</param>
    /// <param name="snacDirectory">The directory holding <c>snac_decoder.json</c> and the graph it names.</param>
    /// <param name="options">How to load the two, or <see langword="null"/> for the defaults.</param>
    /// <param name="cancellationToken">A token to cancel the load.</param>
    /// <returns>The model. Dispose it to release both.</returns>
    /// <exception cref="ArgumentException">A path is not set, or an option is out of range.</exception>
    /// <exception cref="ModelLoadException">
    /// Either is missing or unreadable, the GGUF is not Maya1, or the codec is not the 24 kHz SNAC decoder.
    /// </exception>
    /// <exception cref="NativeLibraryException">The native engine could not be loaded.</exception>
    public static Task<ISpeechModel> LoadFromDirectoryAsync(
        string modelPath,
        string snacDirectory,
        Maya1Options options = null,
        CancellationToken cancellationToken = default)
    {
        RequireCoreContract();
        if (string.IsNullOrWhiteSpace(modelPath)) throw new ArgumentException("The Maya1 GGUF file's path is required.", nameof(modelPath));
        if (string.IsNullOrWhiteSpace(snacDirectory)) throw new ArgumentException("The SNAC codec bundle's directory is required.", nameof(snacDirectory));

        Maya1Options settings = Copy(options);
        return Maya1SpeechDriver.LoadAsync(
            modelPath,
            token => SnacDecoder.LoadFromDirectoryAsync(snacDirectory, settings.SnacOptions, token),
            settings,
            cancellationToken);
    }

    /// <summary>A copy of the caller's options, checked, so that changing them later changes nothing here.</summary>
    private static Maya1Options Copy(Maya1Options options)
    {
        Maya1Options source = options ?? new Maya1Options();
        if (source.ContextSize == 0)
        {
            throw new ArgumentException($"{nameof(Maya1Options)}.{nameof(Maya1Options.ContextSize)} must be at least 1.", nameof(options));
        }

        if (string.IsNullOrWhiteSpace(source.DefaultVoiceDescription))
        {
            throw new ArgumentException(
                $"{nameof(Maya1Options)}.{nameof(Maya1Options.DefaultVoiceDescription)} must describe a voice.", nameof(options));
        }

        return new Maya1Options
        {
            ContextSize = source.ContextSize,
            GpuLayers = source.GpuLayers,
            Threads = source.Threads,
            BatchThreads = source.BatchThreads,
            MaxThreads = source.MaxThreads,
            LoadMode = source.LoadMode,
            SnacOptions = source.SnacOptions,
            DefaultVoiceDescription = source.DefaultVoiceDescription,
            PrependExtraBos = source.PrependExtraBos,
        };
    }

    //The door a SPEECH MODEL comes in through reaches CodeBrix.Ollama.Core - the SNAC decoder's graph is read
    //by the ONNX codec that lives there - so a mismatched install is told so here, in a sentence of its own.
    private static void RequireCoreContract() =>
        CoreContract.Require(CoreContract.Revision, "CodeBrix.Ollama.ModelRunner");
}
