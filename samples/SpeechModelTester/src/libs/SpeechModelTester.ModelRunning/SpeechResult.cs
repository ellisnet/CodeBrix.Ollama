using System;

namespace SpeechModelTester.ModelRunning;

/// <summary>
/// The audio one generation produced: interleaved floating-point samples in the range -1 to 1, the sample
/// rate and the channel count, with what the synthesizer reports about the run.
/// </summary>
public sealed class SpeechResult
{
    /// <summary>
    /// Records one generation's audio.
    /// </summary>
    /// <param name="samples">
    /// The samples, interleaved when there is more than one channel, nominally in the range -1 to 1. The
    /// array is kept, not copied.
    /// </param>
    /// <param name="sampleRate">Samples per second per channel.</param>
    /// <param name="channelCount">How many channels; speech models write one.</param>
    /// <param name="stats">What the synthesizer reports, or <see langword="null"/> for nothing.</param>
    /// <exception cref="ArgumentNullException">The samples are <see langword="null"/>.</exception>
    /// <exception cref="ArgumentOutOfRangeException">The sample rate or the channel count is not positive.</exception>
    /// <exception cref="ArgumentException">The sample count is not a whole number of frames.</exception>
    public SpeechResult(float[] samples, int sampleRate, int channelCount, SpeechGenerationStats stats)
    {
        ArgumentNullException.ThrowIfNull(samples);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(sampleRate);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(channelCount);
        if (samples.Length % channelCount != 0)
        {
            throw new ArgumentException(
                samples.Length + " samples are not a whole number of " + channelCount + "-channel frames.",
                nameof(samples));
        }

        Samples = samples;
        SampleRate = sampleRate;
        ChannelCount = channelCount;
        Stats = stats ?? SpeechGenerationStats.None;
    }

    /// <summary>Gets the samples, interleaved when there is more than one channel.</summary>
    public float[] Samples { get; }

    /// <summary>Gets samples per second per channel.</summary>
    public int SampleRate { get; }

    /// <summary>Gets how many channels there are.</summary>
    public int ChannelCount { get; }

    /// <summary>Gets what the synthesizer reports about the run. Never <see langword="null"/>.</summary>
    public SpeechGenerationStats Stats { get; }

    /// <summary>
    /// Gets or initializes the language the model was handed - a code such as "en", or "auto" - or
    /// <see langword="null"/> when it was handed none (a model that takes no language, or none was given).
    /// </summary>
    public string Language { get; init; }

    /// <summary>Gets how many frames there are: one sample per channel each.</summary>
    public long FrameCount
    {
        get { return Samples.LongLength / ChannelCount; }
    }

    /// <summary>Gets how long the audio plays for.</summary>
    public TimeSpan Duration
    {
        get { return TimeSpan.FromSeconds((double)FrameCount / SampleRate); }
    }
}
