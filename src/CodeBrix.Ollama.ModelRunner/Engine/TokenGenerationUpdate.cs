namespace CodeBrix.Ollama.ModelRunner;

/// <summary>
/// One step of a token-level generation: a token as soon as it is sampled, and then one final update saying
/// why the generation ended.
/// </summary>
internal sealed class TokenGenerationUpdate
{
    /// <summary>The token sampled at this step, or -1 on the final update.</summary>
    public int Token { get; init; } = -1;

    /// <summary>Whether this is the final update.</summary>
    public bool IsFinal { get; init; }

    /// <summary>
    /// Why the generation ended, on the final update: <see cref="FinishReason.Stop"/> for a stop token,
    /// <see cref="FinishReason.Length"/> at the length limit, <see cref="FinishReason.ContextFull"/> when the
    /// context filled. <see cref="FinishReason.None"/> on every other update.
    /// </summary>
    public FinishReason FinishReason { get; init; }

    /// <summary>The token that ended the generation, on a final update whose reason is a stop; otherwise -1.</summary>
    public int StopToken { get; init; } = -1;

    /// <summary>The counts and timings, on the final update only.</summary>
    public GenerationStatistics Statistics { get; init; }
}
