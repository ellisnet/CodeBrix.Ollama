using System;
using System.Threading;
using System.Threading.Tasks;

namespace CodeBrix.Ollama.ModelRunner;

/// <summary>
/// The audio one synthesis produced: float samples at the model's sample rate, the seed that produced them,
/// why generation ended, and what it cost - with a one-call way to save it as a WAV file.
/// </summary>
/// <remarks>
/// THE SAMPLES ARE NOMINALLY IN [-1, 1], interleaved when there is more than one channel, and exactly as the
/// model's decoder wrote them: no gain, normalization or clipping is applied. Save them with
/// <see cref="SaveAsync"/>, or hand them to <see cref="WaveFile"/> or to an audio library of your own.
/// </remarks>
public sealed class SpeechResult
{
    /// <summary>Creates a result.</summary>
    /// <param name="samples">The samples, interleaved when there is more than one channel. Kept, not copied.</param>
    /// <param name="sampleRate">The sample frames per second.</param>
    /// <param name="channels">How many channels the samples are interleaved over.</param>
    /// <param name="seed">The seed the synthesis drew its random numbers from.</param>
    /// <param name="finishReason">Why generation ended.</param>
    /// <param name="statistics">The counts and timings, or <see langword="null"/> for none.</param>
    /// <exception cref="ArgumentNullException"><paramref name="samples"/> is <see langword="null"/>.</exception>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="sampleRate"/> or <paramref name="channels"/> is below one.</exception>
    /// <exception cref="ArgumentException">The samples are not a whole number of frames.</exception>
    public SpeechResult(
        float[] samples, int sampleRate, int channels, uint seed, FinishReason finishReason, SpeechStatistics statistics)
    {
        if (samples == null) throw new ArgumentNullException(nameof(samples));
        if (sampleRate < 1) throw new ArgumentOutOfRangeException(nameof(sampleRate), sampleRate, "A sample rate is at least one.");
        if (channels < 1) throw new ArgumentOutOfRangeException(nameof(channels), channels, "There is at least one channel.");
        if (samples.Length % channels != 0)
        {
            throw new ArgumentException(
                $"{samples.Length} samples are not a whole number of {channels}-channel frames.", nameof(samples));
        }

        Samples = samples;
        SampleRate = sampleRate;
        Channels = channels;
        Seed = seed;
        FinishReason = finishReason;
        Statistics = statistics ?? new SpeechStatistics();
    }

    /// <summary>The samples, interleaved when there is more than one channel. The array is the result's own; nothing else writes to it.</summary>
    public float[] Samples { get; }

    /// <summary>The sample frames per second.</summary>
    public int SampleRate { get; }

    /// <summary>How many channels <see cref="Samples"/> is interleaved over; 1 for mono.</summary>
    public int Channels { get; }

    /// <summary>The number of sample frames: <see cref="Samples"/>' length divided by <see cref="Channels"/>.</summary>
    public long FrameCount => Samples.Length / Channels;

    /// <summary>How long the audio lasts.</summary>
    public TimeSpan Duration => TimeSpan.FromSeconds((double)FrameCount / SampleRate);

    /// <summary>
    /// The seed this synthesis drew every random number from - the one the request named, or the fresh one
    /// drawn when it named none. Pass it as <see cref="SpeechRequest.Seed"/> to reproduce the audio.
    /// </summary>
    public uint Seed { get; }

    /// <summary>
    /// Why generation ended: <see cref="FinishReason.Stop"/> when the model ended the audio itself;
    /// <see cref="FinishReason.Length"/> when it reached
    /// <see cref="SpeechGenerationOptions.MaxNewTokens"/> first and <see cref="FinishReason.ContextFull"/>
    /// when the context filled first - in both of those the audio is cut off where the limit fell.
    /// </summary>
    public FinishReason FinishReason { get; }

    /// <summary>Whether the audio was cut off by a limit rather than ended by the model: <see cref="FinishReason.Length"/> or <see cref="FinishReason.ContextFull"/>.</summary>
    public bool IsTruncated => FinishReason == FinishReason.Length || FinishReason == FinishReason.ContextFull;

    /// <summary>The counts and timings.</summary>
    public SpeechStatistics Statistics { get; }

    /// <summary>The audio as the bytes of a WAV file.</summary>
    /// <param name="format">How each sample is stored. <see cref="WaveSampleFormat.Pcm16"/> by default.</param>
    /// <returns>The file's bytes.</returns>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="format"/> is not a defined value.</exception>
    public byte[] ToWave(WaveSampleFormat format = WaveSampleFormat.Pcm16) =>
        WaveFile.Write(Samples, SampleRate, Channels, format);

    /// <summary>Saves the audio as a WAV file.</summary>
    /// <param name="path">Where to write it. An existing file is replaced.</param>
    /// <param name="format">
    /// How each sample is stored: <see cref="WaveSampleFormat.Pcm16"/> (the default), which every player
    /// reads, or <see cref="WaveSampleFormat.Float32"/>, which keeps every sample exactly as generated.
    /// </param>
    /// <param name="cancellationToken">A token to cancel the write.</param>
    /// <returns>A task that completes when the file is on disk.</returns>
    /// <exception cref="ArgumentException"><paramref name="path"/> is not set.</exception>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="format"/> is not a defined value.</exception>
    public Task SaveAsync(
        string path, WaveSampleFormat format = WaveSampleFormat.Pcm16, CancellationToken cancellationToken = default) =>
        WaveFile.WriteAsync(path, Samples, SampleRate, Channels, format, cancellationToken);
}
