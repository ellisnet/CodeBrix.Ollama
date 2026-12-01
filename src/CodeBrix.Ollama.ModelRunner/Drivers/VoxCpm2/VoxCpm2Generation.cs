using System;
using System.Collections.Generic;

namespace CodeBrix.Ollama.ModelRunner;

/// <summary>What VoxCPM2's generation loop produced: the kept attempt's patches, why it ended, and what it cost.</summary>
internal sealed class VoxCpm2Generation
{
    /// <summary>Creates the result.</summary>
    /// <param name="patches">The kept attempt's patches, each channel-major.</param>
    /// <param name="finishReason">Why the kept attempt ended.</param>
    /// <param name="attempts">How many attempts were made, the kept one included.</param>
    /// <param name="generatedPatches">The patches every attempt generated, the discarded ones included.</param>
    /// <param name="prefillDuration">How long the prompt took.</param>
    /// <param name="generationDuration">How long every attempt's patches took.</param>
    internal VoxCpm2Generation(
        IReadOnlyList<float[]> patches,
        FinishReason finishReason,
        int attempts,
        int generatedPatches,
        TimeSpan prefillDuration,
        TimeSpan generationDuration)
    {
        Patches = patches;
        FinishReason = finishReason;
        Attempts = attempts;
        GeneratedPatches = generatedPatches;
        PrefillDuration = prefillDuration;
        GenerationDuration = generationDuration;
    }

    /// <summary>The kept attempt's patches, each channel-major <c>[feat_dim][patch_size]</c>.</summary>
    internal IReadOnlyList<float[]> Patches { get; }

    /// <summary>Why the kept attempt ended: <see cref="FinishReason.Stop"/> when the stop head ended it.</summary>
    internal FinishReason FinishReason { get; }

    /// <summary>How many attempts were made, the kept one included.</summary>
    internal int Attempts { get; }

    /// <summary>The patches every attempt generated, the discarded attempts' included.</summary>
    internal int GeneratedPatches { get; }

    /// <summary>How long the prompt took through the embedding and both language models.</summary>
    internal TimeSpan PrefillDuration { get; }

    /// <summary>How long every attempt's patches took.</summary>
    internal TimeSpan GenerationDuration { get; }
}
