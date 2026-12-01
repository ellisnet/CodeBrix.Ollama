using System;
using System.Collections.Generic;

namespace CodeBrix.Ollama.ModelManager;

/// <summary>
/// One single-precision tensor of a SNAC decoder's plain state dictionary - its name, its shape and its values
/// in row-major order - as the graph builder reads it. A weight-normalized convolution's weight is already
/// folded by the time it is one of these.
/// </summary>
internal sealed class SnacTensor
{
    internal SnacTensor(string name, IReadOnlyList<long> shape, float[] values)
    {
        if (string.IsNullOrEmpty(name))
        {
            throw new ArgumentException("A tensor name is required.", nameof(name));
        }

        Name = name;
        Shape = shape ?? throw new ArgumentNullException(nameof(shape));
        Values = values ?? throw new ArgumentNullException(nameof(values));

        long count = 1;
        foreach (long dimension in shape)
        {
            if (dimension < 0)
            {
                throw new ArgumentException("The tensor " + name + " has a negative dimension.", nameof(shape));
            }

            count = checked(count * dimension);
        }

        if (count != values.Length)
        {
            throw new ArgumentException("The tensor " + name + " has " + values.Length + " values for a shape that " +
                "holds " + count + ".", nameof(values));
        }
    }

    /// <summary>The name, as a plain state dictionary spells it.</summary>
    internal string Name { get; }

    /// <summary>The dimensions, outermost first.</summary>
    internal IReadOnlyList<long> Shape { get; }

    /// <summary>The values, in row-major order.</summary>
    internal float[] Values { get; }

    /// <summary>Whether the shape is exactly <paramref name="expected"/>.</summary>
    /// <param name="expected">The shape to compare with.</param>
    /// <returns><see langword="true"/> when every dimension matches.</returns>
    internal bool HasShape(IReadOnlyList<long> expected)
    {
        return SameShape(Shape, expected);
    }

    /// <summary>Whether two shapes are the same, dimension for dimension.</summary>
    /// <param name="left">One shape.</param>
    /// <param name="right">The other.</param>
    /// <returns><see langword="true"/> when they match.</returns>
    internal static bool SameShape(IReadOnlyList<long> left, IReadOnlyList<long> right)
    {
        if (left == null || right == null || left.Count != right.Count)
        {
            return false;
        }

        for (int i = 0; i < left.Count; i++)
        {
            if (left[i] != right[i])
            {
                return false;
            }
        }

        return true;
    }

    /// <summary>Describes a shape the way the messages print it, for example <c>[768, 1, 7]</c>.</summary>
    /// <param name="shape">The shape.</param>
    /// <returns>The description.</returns>
    internal static string Describe(IReadOnlyList<long> shape)
    {
        return "[" + string.Join(", ", shape) + "]";
    }

    /// <summary>Returns the tensor name.</summary>
    /// <returns>The value of <see cref="Name"/>.</returns>
    public override string ToString()
    {
        return Name;
    }
}
