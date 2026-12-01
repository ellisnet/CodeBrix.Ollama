namespace CodeBrix.Ollama.ModelRunner;

/// <summary>
/// One matrix multiply a convolution is made of: which input position each tap of the kernel reads for a given
/// output column, where that column lands in the output, and the weight laid out for the multiply.
/// </summary>
/// <remarks>
/// <para>
/// BOTH OPERATORS ARE WRITTEN AS THE SAME THING. Output column <c>q</c> of a phase is the output position
/// <c>q * OutputStride + OutputOffset</c>, and tap <c>j</c> of the kernel reads input position
/// <c>q * InputStride + TapOffsets[j]</c>, or nought where that falls outside the input. A <c>Conv</c> is one
/// phase: the output is walked one position at a time, the input at the stride, and a tap's offset is its
/// dilated position less the padding at the start.
/// </para>
/// <para>
/// A <c>ConvTranspose</c> is <c>stride</c> phases, one per remainder of the output position (plus the padding
/// at the start) divided by the stride. Output position <c>t</c> receives input position <c>i</c> through tap
/// <c>k</c> exactly when <c>t + pad = i * stride + k * dilation</c>, so the taps that reach the outputs of one
/// remainder are the taps whose dilated position has that remainder, and each of them reads a FIXED distance
/// back along the input. Gathered that way, every output position is computed exactly once, by one phase,
/// with no scattered additions and nothing for two threads to collide over - and the taps that can never
/// reach a phase are not multiplied at all, which is what an upsampling layer's own arithmetic is.
/// </para>
/// <para>
/// THE WEIGHT IS PACKED FOR THE MULTIPLY: group by group, then in blocks of <see cref="OnnxConvolutionGemm.Rows"/>
/// output channels, then reduction step by reduction step, the block's channels side by side. The reduction
/// runs over (input channel, tap), the tap fastest, so consecutive steps read the same input row. A block
/// past the last output channel is padded with zeros and never stored.
/// </para>
/// </remarks>
internal sealed class OnnxConvolutionPhase
{
    /// <summary>Creates a phase.</summary>
    /// <param name="inputStride">How far along the input one output column moves.</param>
    /// <param name="tapOffsets">For each tap this phase multiplies, the input position it reads at column nought.</param>
    /// <param name="outputStride">How far along the output one column moves.</param>
    /// <param name="outputOffset">The output position of column nought.</param>
    /// <param name="packed">The weight, packed as the remarks describe.</param>
    /// <param name="reduction">The length of the reduction: input channels per group times taps.</param>
    internal OnnxConvolutionPhase(
        int inputStride, int[] tapOffsets, int outputStride, int outputOffset, float[] packed, int reduction)
    {
        InputStride = inputStride;
        TapOffsets = tapOffsets;
        OutputStride = outputStride;
        OutputOffset = outputOffset;
        Packed = packed;
        Reduction = reduction;
    }

    /// <summary>How far along the input one output column moves.</summary>
    internal int InputStride { get; }

    /// <summary>For each tap this phase multiplies, the input position it reads at column nought.</summary>
    internal int[] TapOffsets { get; }

    /// <summary>How many taps this phase multiplies, which can be none.</summary>
    internal int Taps => TapOffsets.Length;

    /// <summary>How far along the output one column moves.</summary>
    internal int OutputStride { get; }

    /// <summary>The output position of column nought, which may be negative.</summary>
    internal int OutputOffset { get; }

    /// <summary>The weight, packed for the multiply.</summary>
    internal float[] Packed { get; }

    /// <summary>The length of the reduction: input channels per group times taps.</summary>
    internal int Reduction { get; }

    /// <summary>The first output column that lands at or after output position nought.</summary>
    /// <remarks>It may be at or past <see cref="ColumnEnd"/>, when no column of this phase lands inside the output.</remarks>
    internal int FirstColumn => (int)CeilingDivide(-(long)OutputOffset, OutputStride);

    /// <summary>One past the last output column that lands inside an output of a given length.</summary>
    /// <param name="outputLength">The output's length.</param>
    /// <returns>The column.</returns>
    internal int ColumnEnd(int outputLength) =>
        (int)(FloorDivide(outputLength - 1L - OutputOffset, OutputStride) + 1);

    private static long FloorDivide(long value, long divisor)
    {
        long quotient = value / divisor;
        return value % divisor != 0 && value < 0 ? quotient - 1 : quotient;
    }

    private static long CeilingDivide(long value, long divisor)
    {
        long quotient = value / divisor;
        return value % divisor != 0 && value > 0 ? quotient + 1 : quotient;
    }
}
