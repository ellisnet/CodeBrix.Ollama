using System;

namespace CodeBrix.Ollama.ModelRunner;

/// <summary>
/// Counts and timings for one synthesis: how big the prompt was, how many tokens the model wrote and how many
/// of them became audio, and where the time went.
/// </summary>
/// <remarks>
/// A model with no token-writing stage reports nought for the token counts and puts all of its time under
/// <see cref="DecodeDuration"/>.
/// </remarks>
public sealed class SpeechStatistics
{
    /// <summary>The number of tokens the prompt was.</summary>
    public int PromptTokens { get; init; }

    /// <summary>The number of tokens the model generated, not counting the one that ended the audio.</summary>
    public int GeneratedTokens { get; init; }

    /// <summary>The number of generated tokens that were turned into audio.</summary>
    public int AudioTokens { get; init; }

    /// <summary>
    /// The number of generated tokens that were NOT turned into audio: anything outside the model's audio
    /// codes, and the tokens of a last frame the model left incomplete. Nought in a normal run.
    /// </summary>
    public int DiscardedTokens { get; init; }

    /// <summary>
    /// How many times the synthesis was thrown away and started again because the model's own rule judged the
    /// attempt bad - VoxCPM2's <c>retry_badcase</c>, which retries a run that never ended with the next seed. The
    /// discarded attempts' tokens are counted in <see cref="GeneratedTokens"/> and <see cref="DiscardedTokens"/>.
    /// Nought in a normal run, and always nought for a model with no such rule.
    /// </summary>
    public int Retries { get; init; }

    /// <summary>The number of codec frames decoded into audio. For Maya1, one per seven audio tokens, 85.3 ms each.</summary>
    public int CodecFrames { get; init; }

    /// <summary>How long evaluating the prompt took.</summary>
    public TimeSpan PromptDuration { get; init; }

    /// <summary>How long generating the tokens took.</summary>
    public TimeSpan GenerationDuration { get; init; }

    /// <summary>How long the codec took to turn the tokens into samples.</summary>
    public TimeSpan DecodeDuration { get; init; }

    /// <summary>How long the whole synthesis took, from the request to the samples, including preparing the prompt.</summary>
    public TimeSpan TotalDuration { get; init; }

    /// <summary>Tokens generated per second, or 0 when nothing was generated.</summary>
    public double TokensPerSecond =>
        GenerationDuration.TotalSeconds > 0 ? GeneratedTokens / GenerationDuration.TotalSeconds : 0;
}
