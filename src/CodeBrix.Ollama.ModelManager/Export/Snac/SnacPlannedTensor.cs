using System;
using System.Collections.Generic;

namespace CodeBrix.Ollama.ModelManager;

/// <summary>
/// One tensor of the plain decoder state dictionary, and where in the checkpoint its values come from: a
/// tensor read as it stands, or a weight-normalized layer's direction and magnitude, folded into one weight.
/// </summary>
internal sealed class SnacPlannedTensor
{
    internal SnacPlannedTensor(string name, IReadOnlyList<long> shape, CheckpointTensor source,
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

    /// <summary>The name in the plain state dictionary, for example <c>decoder.model.0.weight</c>.</summary>
    internal string Name { get; }

    /// <summary>The shape, which the checkpoint's tensor has been checked to have.</summary>
    internal IReadOnlyList<long> Shape { get; }

    /// <summary>The tensor read as it stands, or a weight-normalized layer's direction.</summary>
    internal CheckpointTensor Source { get; }

    /// <summary>A weight-normalized layer's magnitude, or <see langword="null"/> for a tensor read as it stands.</summary>
    internal CheckpointTensor Magnitude { get; }

    /// <summary>Whether the tensor is a weight folded out of a magnitude and a direction.</summary>
    internal bool IsFolded => Magnitude != null;

    /// <summary>Returns the plain name.</summary>
    /// <returns>The value of <see cref="Name"/>.</returns>
    public override string ToString()
    {
        return Name;
    }
}
