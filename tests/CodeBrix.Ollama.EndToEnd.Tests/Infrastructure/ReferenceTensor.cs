using System;
using System.Collections.Generic;

namespace CodeBrix.Ollama.EndToEnd.Tests;

/// <summary>
/// One named weight as a checkpoint holds it: a shape and its values in row-major order. The plain form the
/// reference decoder and the checkpoint readers of this project share.
/// </summary>
public sealed class ReferenceTensor
{
    /// <summary>Creates a tensor.</summary>
    /// <param name="shape">The shape.</param>
    /// <param name="values">The values, row-major; as many as the shape holds.</param>
    /// <exception cref="ArgumentException">The values are not as many as the shape holds.</exception>
    public ReferenceTensor(IReadOnlyList<long> shape, float[] values)
    {
        long count = 1;
        foreach (long dimension in shape) count *= dimension;
        if (count != values.Length)
        {
            throw new ArgumentException($"A shape of {count} values was given {values.Length}.", nameof(values));
        }

        Shape = shape;
        Values = values;
    }

    /// <summary>The shape.</summary>
    public IReadOnlyList<long> Shape { get; }

    /// <summary>The values, row-major.</summary>
    public float[] Values { get; }
}
