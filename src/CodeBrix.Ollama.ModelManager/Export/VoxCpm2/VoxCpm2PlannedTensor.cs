using System;
using System.Collections.Generic;

namespace CodeBrix.Ollama.ModelManager;

/// <summary>
/// One tensor an exported VoxCPM2 graph is built from, and where in a checkpoint its values come from: a tensor read
/// as it stands, or a weight-normalized layer's direction and magnitude, folded into one weight.
/// </summary>
internal sealed class VoxCpm2PlannedTensor
{
    internal VoxCpm2PlannedTensor(string name, IReadOnlyList<long> shape, CheckpointTensor source,
        CheckpointTensor magnitude)
    {
        if (string.IsNullOrEmpty(name))
        {
            throw new ArgumentException("A tensor name is required.", nameof(name));
        }

        Name = name;
        Shape = shape ?? throw new ArgumentNullException(nameof(shape));
        Source = source ?? throw new ArgumentNullException(nameof(source));
        Magnitude = magnitude;
    }

    /// <summary>The name the graphs know it by: the checkpoint's own name, or <c>&lt;module&gt;.weight</c> for a folded one.</summary>
    internal string Name { get; }

    /// <summary>The shape, which the checkpoint's tensor has been checked to have.</summary>
    internal IReadOnlyList<long> Shape { get; }

    /// <summary>The tensor read as it stands, or a weight-normalized layer's direction.</summary>
    internal CheckpointTensor Source { get; }

    /// <summary>A weight-normalized layer's magnitude, or <see langword="null"/>.</summary>
    internal CheckpointTensor Magnitude { get; }

    /// <summary>Whether the tensor is folded out of a magnitude and a direction.</summary>
    internal bool IsFolded => Magnitude != null;

    /// <summary>The number of values.</summary>
    internal long ElementCount => Source.ElementCount;

    public override string ToString() => Name;
}
