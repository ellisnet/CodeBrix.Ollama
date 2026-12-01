using System;
using System.Collections.Generic;

namespace CodeBrix.Ollama.ModelManager;

/// <summary>
/// Folds a weight-normalized layer's two tensors back into the one weight the layer computes from them:
/// <c>w = g * v / ||v||</c>, with the norm taken the way <c>torch.nn.utils.weight_norm</c> takes it by default.
/// </summary>
/// <remarks>
/// <para>
/// THE DEFAULT IS <c>dim=0</c>, and it is the same for a convolution and for a transposed one: the norm is
/// <c>norm_except_dim(v, 2, 0)</c>, one Euclidean norm per entry of dimension nought, over every other dimension.
/// For a <c>Conv1d</c>, whose weight is <c>[out, in / groups, kernel]</c>, that is one norm per output channel;
/// for a <c>ConvTranspose1d</c>, whose weight is <c>[in, out / groups, kernel]</c>, it is one norm per INPUT
/// channel. The magnitude <c>g</c> holds one value per entry of dimension nought, shaped
/// <c>[size, 1, 1]</c>.
/// </para>
/// <para>
/// A checkpoint names the two tensors in one of two ways. The parametrization API
/// (<c>torch.nn.utils.parametrizations.weight_norm</c>, which SNAC uses) stores
/// <c>parametrizations.weight.original0</c> - the magnitude - and <c>parametrizations.weight.original1</c> - the
/// direction, the order its <c>right_inverse</c> returns them in. The older hook API stores the same two as
/// <c>weight_g</c> and <c>weight_v</c>, and the framework's own loading hook maps those names on to the newer
/// ones. Both compute the weight with <c>torch._weight_norm(v, g, 0)</c>, whose CPU kernel works out one scale
/// <c>g / norm</c> per row and multiplies the row's values by it; this does the same, single precision
/// throughout except that the sum of squares is accumulated in double precision, so the folded weight agrees
/// with the framework's to within the rounding of that one sum.
/// </para>
/// </remarks>
internal static class SnacWeightNorm
{
    /// <summary>The suffix of the magnitude under the parametrization API.</summary>
    internal const string ParametrizationMagnitudeSuffix = ".parametrizations.weight.original0";

    /// <summary>The suffix of the direction under the parametrization API.</summary>
    internal const string ParametrizationDirectionSuffix = ".parametrizations.weight.original1";

    /// <summary>The suffix of the magnitude under the older hook API.</summary>
    internal const string LegacyMagnitudeSuffix = ".weight_g";

    /// <summary>The suffix of the direction under the older hook API.</summary>
    internal const string LegacyDirectionSuffix = ".weight_v";

    /// <summary>What the export records when a checkpoint uses the parametrization API.</summary>
    internal const string ParametrizationNaming = "parametrizations";

    /// <summary>What the export records when a checkpoint uses the older hook API.</summary>
    internal const string LegacyNaming = "weight_g/weight_v";

    /// <summary>
    /// Folds a magnitude and a direction into a weight.
    /// </summary>
    /// <param name="name">The layer, for the message.</param>
    /// <param name="magnitude">The magnitude <c>g</c>: one value per entry of the direction's dimension nought.</param>
    /// <param name="direction">The direction <c>v</c>, in row-major order.</param>
    /// <param name="directionShape">The direction's shape, outermost first.</param>
    /// <returns>The weight, in the direction's shape and order.</returns>
    /// <exception cref="CheckpointFormatException">
    /// A row of the direction is all nought, so it has no direction to scale; the framework would write
    /// not-a-number into that row.
    /// </exception>
    internal static float[] Fold(string name, IReadOnlyList<float> magnitude, IReadOnlyList<float> direction,
        IReadOnlyList<long> directionShape)
    {
        if (magnitude == null)
        {
            throw new ArgumentNullException(nameof(magnitude));
        }

        if (direction == null)
        {
            throw new ArgumentNullException(nameof(direction));
        }

        if (directionShape == null || directionShape.Count == 0)
        {
            throw new ArgumentException("The direction of " + name + " has no dimensions.", nameof(directionShape));
        }

        long rows = directionShape[0];
        long rowLength = 1;
        for (int i = 1; i < directionShape.Count; i++)
        {
            rowLength = checked(rowLength * directionShape[i]);
        }

        if (magnitude.Count != rows || direction.Count != checked(rows * rowLength))
        {
            throw new ArgumentException("The magnitude and direction of " + name + " do not fit the shape " +
                SnacTensor.Describe(directionShape) + ".", nameof(directionShape));
        }

        var weight = new float[direction.Count];
        for (long row = 0; row < rows; row++)
        {
            long start = row * rowLength;
            double sum = 0;
            for (long i = 0; i < rowLength; i++)
            {
                double value = direction[(int)(start + i)];
                sum += value * value;
            }

            float norm = (float)Math.Sqrt(sum);
            if (norm == 0f)
            {
                throw new CheckpointFormatException("Row " + row + " of the weight-normalized layer " + name +
                    " has a direction that is all nought, so its weight cannot be worked out.");
            }

            float scale = magnitude[(int)row] / norm;
            for (long i = 0; i < rowLength; i++)
            {
                weight[start + i] = direction[(int)(start + i)] * scale;
            }
        }

        return weight;
    }
}
