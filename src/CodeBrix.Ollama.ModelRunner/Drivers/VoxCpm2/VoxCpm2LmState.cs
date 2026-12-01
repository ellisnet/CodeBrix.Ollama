namespace CodeBrix.Ollama.ModelRunner;

/// <summary>
/// Where VoxCPM2's two language models stand between patches: the hidden states that drive the next patch, how
/// many positions their caches hold, and the caches themselves. It is never changed once made - a step makes a
/// new one - so the state after the prompt can start every attempt of a synthesis.
/// </summary>
internal sealed class VoxCpm2LmState
{
    /// <summary>Creates the state.</summary>
    /// <param name="lmHidden">The text-semantic LM's hidden state for the next patch.</param>
    /// <param name="residualHidden">The residual LM's hidden state for the next patch.</param>
    /// <param name="positions">The positions both caches hold.</param>
    /// <param name="cache">The caches, in whatever form the network keeps them.</param>
    internal VoxCpm2LmState(float[] lmHidden, float[] residualHidden, int positions, object cache)
    {
        LmHidden = lmHidden;
        ResidualHidden = residualHidden;
        Positions = positions;
        Cache = cache;
    }

    /// <summary>The text-semantic LM's hidden state for the next patch: the prompt's last row, then FSQ outputs.</summary>
    internal float[] LmHidden { get; }

    /// <summary>The residual LM's hidden state for the next patch.</summary>
    internal float[] ResidualHidden { get; }

    /// <summary>The positions both caches hold: the prompt's length, plus one per step.</summary>
    internal int Positions { get; }

    /// <summary>The caches, in whatever form the network keeps them.</summary>
    internal object Cache { get; }
}
