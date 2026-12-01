using System.Collections.Generic;

namespace CodeBrix.Ollama.ModelRunner;

/// <summary>A VoxCPM2 prompt as ids: the text's tokens followed by the appended audio-start token.</summary>
internal sealed class VoxCpm2TokenizedText
{
    /// <summary>Creates the prompt.</summary>
    /// <param name="ids">Every id, the appended ones included.</param>
    /// <param name="textLength">The number of the text's own ids, before the appended ones.</param>
    /// <param name="tokens">The text's token strings, for diagnostics.</param>
    internal VoxCpm2TokenizedText(long[] ids, int textLength, IReadOnlyList<string> tokens)
    {
        Ids = ids;
        TextLength = textLength;
        Tokens = tokens;
    }

    /// <summary>Every id, the appended ones included: what the text-embedding graph is given.</summary>
    internal long[] Ids { get; }

    /// <summary><c>L</c>: the number of the text's own ids, which the length limits and the bad-case rule are reckoned from.</summary>
    internal int TextLength { get; }

    /// <summary>The text's token strings.</summary>
    internal IReadOnlyList<string> Tokens { get; }
}
