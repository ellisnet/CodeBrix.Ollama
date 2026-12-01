using System.Collections.Generic;

namespace CodeBrix.Ollama.ModelRunner;

/// <summary>
/// A whole token-level generation: what it produced, the token that ended it, why it ended and what it cost.
/// </summary>
internal sealed class TokenGenerationResult
{
    /// <summary>The generated tokens in order. A stop token is not among them.</summary>
    public IReadOnlyList<int> Tokens { get; init; }

    /// <summary>The token that ended the generation, or -1 when it ended for another reason.</summary>
    public int StopToken { get; init; } = -1;

    /// <summary>Why it ended: <see cref="FinishReason.Stop"/>, <see cref="FinishReason.Length"/> or <see cref="FinishReason.ContextFull"/>.</summary>
    public FinishReason FinishReason { get; init; }

    /// <summary>The counts and timings.</summary>
    public GenerationStatistics Statistics { get; init; }
}
