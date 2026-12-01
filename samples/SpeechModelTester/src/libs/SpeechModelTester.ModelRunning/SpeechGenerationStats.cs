using System;

namespace SpeechModelTester.ModelRunning;

/// <summary>
/// What a synthesizer reports about one generation, beyond the audio itself: the token counts, the codec
/// frames, where the time went, why it stopped and whether the audio was cut off.
/// </summary>
/// <remarks>
/// A model with no token-writing stage reports nought for the token counts. The timings are the model's own
/// (ModelRunner's SpeechStatistics), measured inside the synthesis; the application's own phase timings are
/// measured around it.
/// </remarks>
public sealed class SpeechGenerationStats
{
    private readonly int _audioTokens;
    private readonly int _discardedTokens;
    private readonly int _codecFrames;
    private readonly int _retries;
    private readonly TimeSpan _promptDuration;
    private readonly TimeSpan _generationDuration;
    private readonly TimeSpan _decodeDuration;
    private readonly TimeSpan _totalDuration;

    /// <summary>
    /// Records the statistics of one generation.
    /// </summary>
    /// <param name="promptTokens">How many tokens the prompt was, or zero when the model has no such notion.</param>
    /// <param name="generatedTokens">How many tokens were generated, or zero when the model has no such notion.</param>
    /// <param name="finishReason">
    /// Why generation stopped, for example "end of speech" or "token limit reached", or <see langword="null"/>.
    /// </param>
    /// <exception cref="ArgumentOutOfRangeException">A count is negative.</exception>
    public SpeechGenerationStats(int promptTokens, int generatedTokens, string finishReason)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(promptTokens);
        ArgumentOutOfRangeException.ThrowIfNegative(generatedTokens);

        PromptTokens = promptTokens;
        GeneratedTokens = generatedTokens;
        FinishReason = string.IsNullOrWhiteSpace(finishReason) ? null : finishReason;
    }

    /// <summary>Gets statistics that say nothing.</summary>
    public static SpeechGenerationStats None { get; } = new SpeechGenerationStats(0, 0, null);

    /// <summary>Gets how many tokens the prompt was, or zero.</summary>
    public int PromptTokens { get; }

    /// <summary>Gets how many tokens were generated, or zero.</summary>
    public int GeneratedTokens { get; }

    /// <summary>Gets why generation stopped, or <see langword="null"/>.</summary>
    public string FinishReason { get; }

    /// <summary>Gets or initializes how many of the generated tokens became audio, or zero.</summary>
    /// <exception cref="ArgumentOutOfRangeException">The value is negative.</exception>
    public int AudioTokens
    {
        get { return _audioTokens; }
        init { _audioTokens = NotNegative(value, nameof(AudioTokens)); }
    }

    /// <summary>
    /// Gets or initializes how many of the generated tokens did NOT become audio - anything outside the audio
    /// codes, and the tokens of an incomplete last frame. Nought in a normal run.
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException">The value is negative.</exception>
    public int DiscardedTokens
    {
        get { return _discardedTokens; }
        init { _discardedTokens = NotNegative(value, nameof(DiscardedTokens)); }
    }

    /// <summary>
    /// Gets or initializes how many attempts the model threw away and ran again with the next seed - VoxCPM2's
    /// <c>retry_badcase</c>, for a run its stop head never ended. Their tokens are counted in
    /// <see cref="GeneratedTokens"/> and <see cref="DiscardedTokens"/>. Nought in a normal run, and always nought
    /// for a model with no such rule.
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException">The value is negative.</exception>
    public int Retries
    {
        get { return _retries; }
        init { _retries = NotNegative(value, nameof(Retries)); }
    }

    /// <summary>Gets or initializes how many codec frames were decoded into audio, or zero.</summary>
    /// <exception cref="ArgumentOutOfRangeException">The value is negative.</exception>
    public int CodecFrames
    {
        get { return _codecFrames; }
        init { _codecFrames = NotNegative(value, nameof(CodecFrames)); }
    }

    /// <summary>Gets or initializes how long evaluating the prompt took.</summary>
    /// <exception cref="ArgumentOutOfRangeException">The value is negative.</exception>
    public TimeSpan PromptDuration
    {
        get { return _promptDuration; }
        init { _promptDuration = NotNegative(value, nameof(PromptDuration)); }
    }

    /// <summary>Gets or initializes how long generating the tokens took.</summary>
    /// <exception cref="ArgumentOutOfRangeException">The value is negative.</exception>
    public TimeSpan GenerationDuration
    {
        get { return _generationDuration; }
        init { _generationDuration = NotNegative(value, nameof(GenerationDuration)); }
    }

    /// <summary>Gets or initializes how long the codec took to turn the tokens into samples.</summary>
    /// <exception cref="ArgumentOutOfRangeException">The value is negative.</exception>
    public TimeSpan DecodeDuration
    {
        get { return _decodeDuration; }
        init { _decodeDuration = NotNegative(value, nameof(DecodeDuration)); }
    }

    /// <summary>Gets or initializes how long the whole synthesis took, as the model measured it.</summary>
    /// <exception cref="ArgumentOutOfRangeException">The value is negative.</exception>
    public TimeSpan TotalDuration
    {
        get { return _totalDuration; }
        init { _totalDuration = NotNegative(value, nameof(TotalDuration)); }
    }

    /// <summary>
    /// Gets or initializes whether the audio was cut off by a limit - the token limit or a full context -
    /// rather than ended by the model. Such audio stops mid-word: split the text, or raise the limit.
    /// </summary>
    public bool IsTruncated { get; init; }

    /// <summary>Gets tokens generated per second of <see cref="GenerationDuration"/>, or 0 when nothing was timed.</summary>
    public double TokensPerSecond
    {
        get { return _generationDuration > TimeSpan.Zero ? GeneratedTokens / _generationDuration.TotalSeconds : 0d; }
    }

    /// <summary>Gets whether the model reported any timing at all.</summary>
    public bool HasTimings
    {
        get
        {
            return _promptDuration > TimeSpan.Zero || _generationDuration > TimeSpan.Zero
                || _decodeDuration > TimeSpan.Zero || _totalDuration > TimeSpan.Zero;
        }
    }

    private static int NotNegative(int value, string name)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(value, name);
        return value;
    }

    private static TimeSpan NotNegative(TimeSpan value, string name)
    {
        if (value < TimeSpan.Zero)
        {
            throw new ArgumentOutOfRangeException(name, value, "A duration cannot be negative.");
        }
        return value;
    }
}
