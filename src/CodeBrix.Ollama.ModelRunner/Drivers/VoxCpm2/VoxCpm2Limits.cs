namespace CodeBrix.Ollama.ModelRunner;

/// <summary>The limits one VoxCPM2 synthesis of a particular prompt runs under.</summary>
internal sealed class VoxCpm2Limits
{
    /// <summary>Creates the limits.</summary>
    /// <param name="maxPatches">The most patches one attempt may generate.</param>
    /// <param name="minPatches">The fewest patches the audio can have before the stop head is obeyed.</param>
    /// <param name="atLimit">What ends a run that reaches <paramref name="maxPatches"/>.</param>
    /// <param name="badCasePatches">An attempt of at least this many patches is a bad case: <c>L * 6.0</c>.</param>
    internal VoxCpm2Limits(int maxPatches, int minPatches, FinishReason atLimit, double badCasePatches)
    {
        MaxPatches = maxPatches;
        MinPatches = minPatches;
        AtLimit = atLimit;
        BadCasePatches = badCasePatches;
    }

    /// <summary>The most patches one attempt may generate: <c>min(int(L * 6.0 + 10), max_len)</c>, within the cache.</summary>
    internal int MaxPatches { get; }

    /// <summary>The fewest patches the audio can have: the stop head is obeyed at step <c>i</c> once <c>i + 1 &gt;= this</c>.</summary>
    internal int MinPatches { get; }

    /// <summary>What ends a run that reaches <see cref="MaxPatches"/>: the request's limit, or the cache's.</summary>
    internal FinishReason AtLimit { get; }

    /// <summary>An attempt of at least this many patches is a bad case: <c>L * retry_badcase_ratio_threshold</c>.</summary>
    internal double BadCasePatches { get; }
}
