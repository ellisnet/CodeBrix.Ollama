using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics.Arm;

namespace CodeBrix.Ollama.ModelRunner;

/// <summary>
/// The matrix multiply a convolution becomes: one piece of one phase - a run of output columns for a run of
/// output channels of one group - computed from the input by gathering it into a small panel and multiplying
/// the packed weight into it, a tile of registers at a time.
/// </summary>
/// <remarks>
/// <para>
/// THE INPUT IS NEVER EXPANDED WHOLE. Writing a convolution as a matrix multiply means building a matrix with
/// one row per (input channel, tap) and one column per output position, and for a long input with many
/// channels that matrix would be gigabytes. Here it is built a block at a time - at most
/// <see cref="ReductionBlock"/> rows by about <see cref="ColumnTarget"/> columns, a quarter of a megabyte -
/// into a panel each thread owns and reuses, and multiplied while it is still in the cache.
/// </para>
/// <para>
/// THE TILE IS FOUR OUTPUT CHANNELS BY A FEW VECTORS OF OUTPUT POSITIONS, held in registers for the whole of a
/// reduction block: every step loads one row of the panel, broadcasts four weights and does a fused multiply-add
/// into each register. The width is <see cref="DefaultColumnVectors"/> vectors: four on a 64-bit Arm
/// processor, which has thirty-two vector registers to hold sixteen sums in, and three elsewhere, which fits
/// twelve sums and the operands into the sixteen an x86-64 processor has. The panel is laid out so that one
/// tile's row is contiguous, and the weight so that one step's four weights are.
/// </para>
/// <para>
/// THE VECTOR PATH IS ALSO THE AVX2 PATH. .NET's <c>Vector</c> is as wide as the processor's own registers -
/// 256 bits on an AVX2 processor, 128 on Arm - and its multiply-add compiles to the fused instruction on both,
/// so there is nothing a hand-written AVX2 tile would do differently. The scalar path computes the same tiles
/// one element at a time, every sum in the order of the reduction, and is what the other is held to.
/// </para>
/// </remarks>
internal static class OnnxConvolutionGemm
{
    /// <summary>How many output channels one tile computes, and how the weight is packed.</summary>
    internal const int Rows = 4;

    /// <summary>How many steps of the reduction one panel holds.</summary>
    internal const int ReductionBlock = 256;

    /// <summary>How many output channels are walked against one panel before the next block of them.</summary>
    internal const int RowBlock = 64;

    /// <summary>About how many output positions one piece of work covers.</summary>
    internal const int ColumnTarget = 256;

    /// <summary>How many output positions one tile of the scalar path covers.</summary>
    internal const int ScalarColumns = 8;

    /// <summary>How many vectors wide a tile of the vector path is on this processor.</summary>
    internal static int DefaultColumnVectors => AdvSimd.Arm64.IsSupported ? 4 : 3;

    /// <summary>How many output positions one tile covers.</summary>
    /// <param name="kind">The arithmetic path.</param>
    /// <param name="columnVectors">How many vectors wide the vector path's tile is: three or four.</param>
    /// <returns>The width of a tile, in output positions.</returns>
    internal static int Columns(OnnxKernelKind kind, int columnVectors) =>
        kind == OnnxKernelKind.Scalar ? ScalarColumns : Vector<float>.Count * columnVectors;

    /// <summary>How many output positions one piece of work covers: a whole number of tiles.</summary>
    /// <param name="columns">The width of a tile.</param>
    /// <returns>The width of a piece of work.</returns>
    internal static int ColumnBlock(int columns) => Math.Max(columns, ColumnTarget / columns * columns);

    /// <summary>How many floats a thread's panel holds.</summary>
    /// <param name="columns">The width of a tile.</param>
    /// <returns>The panel's length.</returns>
    internal static int PanelLength(int columns) => ReductionBlock * ColumnBlock(columns);

    /// <summary>
    /// Computes one piece of a phase: output columns <paramref name="firstColumn"/> up to
    /// <paramref name="endColumn"/> of output channels <paramref name="firstRow"/> up to
    /// <paramref name="endRow"/> of one group of one batch entry.
    /// </summary>
    /// <param name="job">The run.</param>
    /// <param name="batch">The batch entry.</param>
    /// <param name="group">The group.</param>
    /// <param name="phase">The phase.</param>
    /// <param name="firstColumn">The first output column of the phase.</param>
    /// <param name="endColumn">One past the last; at most <see cref="ColumnBlock"/> after the first.</param>
    /// <param name="firstRow">The first output channel within the group; a multiple of <see cref="Rows"/>.</param>
    /// <param name="endRow">One past the last output channel within the group.</param>
    /// <param name="panel">The calling thread's own panel, of <see cref="PanelLength"/> floats.</param>
    internal static void Piece(
        OnnxConvolutionJob job, int batch, int group, OnnxConvolutionPhase phase, int firstColumn, int endColumn,
        int firstRow, int endRow, float[] panel)
    {
        OnnxConvolutionWeight weight = job.Weight;
        int outputLength = job.OutputLength;
        int input = ((batch * weight.InputChannels) + (group * weight.InputPerGroup)) * job.Length;
        int output = ((batch * weight.OutputChannels) + (group * weight.OutputPerGroup)) * outputLength;
        int bias = group * weight.OutputPerGroup;
        int count = endColumn - firstColumn;
        int stride = phase.OutputStride;
        int position = (int)(((long)firstColumn * stride) + phase.OutputOffset);
        int reduction = phase.Reduction;

        if (reduction == 0)
        {
            // No input channel at all: every output is its bias.
            Fill(job, output + position, stride, count, firstRow, endRow, bias);
            return;
        }

        int columns = Columns(job.Kind, job.ColumnVectors);
        int strips = (count + columns - 1) / columns;
        int packedGroup = group * weight.RowBlocks * reduction * Rows;
        float[] packed = phase.Packed;
        float[] result = job.Output;
        float[] biases = job.Bias;
        Span<float> tile = stackalloc float[Rows * columns];

        for (int k0 = 0; k0 < reduction; k0 += ReductionBlock)
        {
            int kc = Math.Min(ReductionBlock, reduction - k0);
            bool accumulate = k0 > 0;
            Gather(job, phase, input, k0, kc, firstColumn, count, columns, panel);

            // A block of output channels is walked against the whole panel before the next block, so that the
            // block's weights stay in the nearest cache while the panel streams past them a strip at a time.
            for (int r0 = firstRow; r0 < endRow; r0 += RowBlock)
            {
                int r1 = Math.Min(endRow, r0 + RowBlock);
                for (int strip = 0; strip < strips; strip++)
                {
                    int width = Math.Min(columns, count - (strip * columns));
                    int right = strip * kc * columns;
                    int at = position + (strip * columns * stride);
                    for (int row = r0; row < r1; row += Rows)
                    {
                        int rows = Math.Min(Rows, r1 - row);
                        int left = packedGroup + ((((row / Rows) * reduction) + k0) * Rows);
                        int target = output + (row * outputLength) + at;
                        if (job.Kind == OnnxKernelKind.Scalar)
                        {
                            TileScalar(packed, left, panel, right, kc, columns, tile);
                            Store(job, tile, columns, rows, width, target, stride, accumulate, bias + row);
                        }
                        else if (rows == Rows && width == columns && stride == 1)
                        {
                            // A whole tile of contiguous outputs is written straight from the registers.
                            float b0 = 0f, b1 = 0f, b2 = 0f, b3 = 0f;
                            if (!accumulate && biases != null)
                            {
                                b0 = biases[bias + row];
                                b1 = biases[bias + row + 1];
                                b2 = biases[bias + row + 2];
                                b3 = biases[bias + row + 3];
                            }

                            TileVector(
                                job.ColumnVectors, packed, left, panel, right, kc, ref result[target], outputLength,
                                accumulate, b0, b1, b2, b3);
                        }
                        else
                        {
                            // A tile at an edge, or one whose outputs are a stride apart, goes through the
                            // scratch tile and is stored element by element.
                            TileVector(
                                job.ColumnVectors, packed, left, panel, right, kc, ref MemoryMarshal.GetReference(tile),
                                columns, false, 0f, 0f, 0f, 0f);
                            Store(job, tile, columns, rows, width, target, stride, accumulate, bias + row);
                        }
                    }
                }
            }
        }
    }

    /// <summary>
    /// Writes the bias - or nought, where there is none - into every output position of a run of output
    /// channels.
    /// </summary>
    /// <param name="job">The run.</param>
    /// <param name="output">Where the first output channel's first position is.</param>
    /// <param name="stride">How far apart the positions are.</param>
    /// <param name="count">How many positions.</param>
    /// <param name="firstRow">The first output channel within the group.</param>
    /// <param name="endRow">One past the last.</param>
    /// <param name="bias">Where the group's biases start.</param>
    internal static void Fill(
        OnnxConvolutionJob job, int output, int stride, int count, int firstRow, int endRow, int bias)
    {
        float[] result = job.Output;
        for (int row = firstRow; row < endRow; row++)
        {
            float value = job.Bias == null ? 0f : job.Bias[bias + row];
            int at = output + (row * job.OutputLength);
            if (stride == 1)
            {
                result.AsSpan(at, count).Fill(value);
                continue;
            }

            for (int j = 0; j < count; j++)
            {
                result[at + (j * stride)] = value;
            }
        }
    }

    /// <summary>
    /// Gathers one block of the reduction for a run of output columns into the panel: strip by strip of
    /// tile-wide columns, each strip one reduction step after another, with a nought wherever a tap reads
    /// outside the input - which is what the padding is.
    /// </summary>
    private static void Gather(
        OnnxConvolutionJob job, OnnxConvolutionPhase phase, int input, int k0, int kc, int firstColumn, int count,
        int columns, float[] panel)
    {
        float[] x = job.Input;
        int length = job.Length;
        int taps = phase.Taps;
        int inputStride = phase.InputStride;
        int strips = (count + columns - 1) / columns;

        for (int p = 0; p < kc; p++)
        {
            int step = k0 + p;
            int channel = step / taps;
            int row = input + (channel * length);
            long offset = phase.TapOffsets[step - (channel * taps)];
            for (int strip = 0; strip < strips; strip++)
            {
                int target = (strip * kc * columns) + (p * columns);
                int width = Math.Min(columns, count - (strip * columns));
                long start = ((long)(firstColumn + (strip * columns)) * inputStride) + offset;
                if (inputStride == 1)
                {
                    if (start >= 0 && start + columns <= length && width == columns)
                    {
                        x.AsSpan(row + (int)start, columns).CopyTo(panel.AsSpan(target, columns));
                        continue;
                    }

                    long low = Math.Max(0, -start);
                    long high = Math.Min(width, length - start);
                    for (int j = 0; j < columns; j++)
                    {
                        panel[target + j] = j >= low && j < high ? x[row + (int)(start + j)] : 0f;
                    }

                    continue;
                }

                for (int j = 0; j < columns; j++)
                {
                    long at = start + ((long)j * inputStride);
                    panel[target + j] = j < width && at >= 0 && at < length ? x[row + (int)at] : 0f;
                }
            }
        }
    }

    /// <summary>
    /// Stores a scratch tile into the output: the bias added on the first block of the reduction, and the
    /// output's own value added on every block after it.
    /// </summary>
    private static void Store(
        OnnxConvolutionJob job, Span<float> tile, int columns, int rows, int width, int target, int stride,
        bool accumulate, int bias)
    {
        float[] result = job.Output;
        for (int r = 0; r < rows; r++)
        {
            int at = target + (r * job.OutputLength);
            int from = r * columns;
            if (accumulate)
            {
                for (int j = 0; j < width; j++)
                {
                    result[at + (j * stride)] += tile[from + j];
                }

                continue;
            }

            float add = job.Bias == null ? 0f : job.Bias[bias + r];
            for (int j = 0; j < width; j++)
            {
                result[at + (j * stride)] = tile[from + j] + add;
            }
        }
    }

    private static void TileScalar(
        float[] packed, int left, float[] panel, int right, int kc, int columns, Span<float> tile)
    {
        tile.Clear();
        for (int p = 0; p < kc; p++)
        {
            int weights = left + (p * Rows);
            int values = right + (p * columns);
            for (int r = 0; r < Rows; r++)
            {
                float weight = packed[weights + r];
                int at = r * columns;
                for (int j = 0; j < columns; j++)
                {
                    tile[at + j] += weight * panel[values + j];
                }
            }
        }
    }

    private static void TileVector(
        int columnVectors, float[] packed, int left, float[] panel, int right, int kc, ref float c, int ldc,
        bool accumulate, float bias0, float bias1, float bias2, float bias3)
    {
        ref float a = ref Unsafe.Add(ref MemoryMarshal.GetArrayDataReference(packed), left);
        ref float b = ref Unsafe.Add(ref MemoryMarshal.GetArrayDataReference(panel), right);
        if (columnVectors == 4)
        {
            Tile4(ref a, ref b, kc, ref c, ldc, accumulate, bias0, bias1, bias2, bias3);
        }
        else
        {
            Tile3(ref a, ref b, kc, ref c, ldc, accumulate, bias0, bias1, bias2, bias3);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Tile4(
        ref float a, ref float b, int kc, ref float c, int ldc, bool accumulate,
        float bias0, float bias1, float bias2, float bias3)
    {
        int v = Vector<float>.Count;
        Vector<float> c00 = Vector<float>.Zero, c01 = Vector<float>.Zero, c02 = Vector<float>.Zero, c03 = Vector<float>.Zero;
        Vector<float> c10 = Vector<float>.Zero, c11 = Vector<float>.Zero, c12 = Vector<float>.Zero, c13 = Vector<float>.Zero;
        Vector<float> c20 = Vector<float>.Zero, c21 = Vector<float>.Zero, c22 = Vector<float>.Zero, c23 = Vector<float>.Zero;
        Vector<float> c30 = Vector<float>.Zero, c31 = Vector<float>.Zero, c32 = Vector<float>.Zero, c33 = Vector<float>.Zero;
        for (int p = 0; p < kc; p++)
        {
            nuint at = (nuint)(p * 4 * v);
            Vector<float> b0 = Vector.LoadUnsafe(ref b, at);
            Vector<float> b1 = Vector.LoadUnsafe(ref b, at + (nuint)v);
            Vector<float> b2 = Vector.LoadUnsafe(ref b, at + (nuint)(2 * v));
            Vector<float> b3 = Vector.LoadUnsafe(ref b, at + (nuint)(3 * v));
            ref float weights = ref Unsafe.Add(ref a, p * Rows);

            Vector<float> w = new Vector<float>(weights);
            c00 = Vector.MultiplyAddEstimate(w, b0, c00);
            c01 = Vector.MultiplyAddEstimate(w, b1, c01);
            c02 = Vector.MultiplyAddEstimate(w, b2, c02);
            c03 = Vector.MultiplyAddEstimate(w, b3, c03);
            w = new Vector<float>(Unsafe.Add(ref weights, 1));
            c10 = Vector.MultiplyAddEstimate(w, b0, c10);
            c11 = Vector.MultiplyAddEstimate(w, b1, c11);
            c12 = Vector.MultiplyAddEstimate(w, b2, c12);
            c13 = Vector.MultiplyAddEstimate(w, b3, c13);
            w = new Vector<float>(Unsafe.Add(ref weights, 2));
            c20 = Vector.MultiplyAddEstimate(w, b0, c20);
            c21 = Vector.MultiplyAddEstimate(w, b1, c21);
            c22 = Vector.MultiplyAddEstimate(w, b2, c22);
            c23 = Vector.MultiplyAddEstimate(w, b3, c23);
            w = new Vector<float>(Unsafe.Add(ref weights, 3));
            c30 = Vector.MultiplyAddEstimate(w, b0, c30);
            c31 = Vector.MultiplyAddEstimate(w, b1, c31);
            c32 = Vector.MultiplyAddEstimate(w, b2, c32);
            c33 = Vector.MultiplyAddEstimate(w, b3, c33);
        }

        Finish4(ref c, 0, v, accumulate, bias0, c00, c01, c02, c03);
        Finish4(ref c, (nuint)ldc, v, accumulate, bias1, c10, c11, c12, c13);
        Finish4(ref c, (nuint)(2 * ldc), v, accumulate, bias2, c20, c21, c22, c23);
        Finish4(ref c, (nuint)(3 * ldc), v, accumulate, bias3, c30, c31, c32, c33);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Tile3(
        ref float a, ref float b, int kc, ref float c, int ldc, bool accumulate,
        float bias0, float bias1, float bias2, float bias3)
    {
        int v = Vector<float>.Count;
        Vector<float> c00 = Vector<float>.Zero, c01 = Vector<float>.Zero, c02 = Vector<float>.Zero;
        Vector<float> c10 = Vector<float>.Zero, c11 = Vector<float>.Zero, c12 = Vector<float>.Zero;
        Vector<float> c20 = Vector<float>.Zero, c21 = Vector<float>.Zero, c22 = Vector<float>.Zero;
        Vector<float> c30 = Vector<float>.Zero, c31 = Vector<float>.Zero, c32 = Vector<float>.Zero;
        for (int p = 0; p < kc; p++)
        {
            nuint at = (nuint)(p * 3 * v);
            Vector<float> b0 = Vector.LoadUnsafe(ref b, at);
            Vector<float> b1 = Vector.LoadUnsafe(ref b, at + (nuint)v);
            Vector<float> b2 = Vector.LoadUnsafe(ref b, at + (nuint)(2 * v));
            ref float weights = ref Unsafe.Add(ref a, p * Rows);

            Vector<float> w = new Vector<float>(weights);
            c00 = Vector.MultiplyAddEstimate(w, b0, c00);
            c01 = Vector.MultiplyAddEstimate(w, b1, c01);
            c02 = Vector.MultiplyAddEstimate(w, b2, c02);
            w = new Vector<float>(Unsafe.Add(ref weights, 1));
            c10 = Vector.MultiplyAddEstimate(w, b0, c10);
            c11 = Vector.MultiplyAddEstimate(w, b1, c11);
            c12 = Vector.MultiplyAddEstimate(w, b2, c12);
            w = new Vector<float>(Unsafe.Add(ref weights, 2));
            c20 = Vector.MultiplyAddEstimate(w, b0, c20);
            c21 = Vector.MultiplyAddEstimate(w, b1, c21);
            c22 = Vector.MultiplyAddEstimate(w, b2, c22);
            w = new Vector<float>(Unsafe.Add(ref weights, 3));
            c30 = Vector.MultiplyAddEstimate(w, b0, c30);
            c31 = Vector.MultiplyAddEstimate(w, b1, c31);
            c32 = Vector.MultiplyAddEstimate(w, b2, c32);
        }

        Finish3(ref c, 0, v, accumulate, bias0, c00, c01, c02);
        Finish3(ref c, (nuint)ldc, v, accumulate, bias1, c10, c11, c12);
        Finish3(ref c, (nuint)(2 * ldc), v, accumulate, bias2, c20, c21, c22);
        Finish3(ref c, (nuint)(3 * ldc), v, accumulate, bias3, c30, c31, c32);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Finish4(
        ref float c, nuint at, int v, bool accumulate, float bias,
        Vector<float> r0, Vector<float> r1, Vector<float> r2, Vector<float> r3)
    {
        if (accumulate)
        {
            r0 += Vector.LoadUnsafe(ref c, at);
            r1 += Vector.LoadUnsafe(ref c, at + (nuint)v);
            r2 += Vector.LoadUnsafe(ref c, at + (nuint)(2 * v));
            r3 += Vector.LoadUnsafe(ref c, at + (nuint)(3 * v));
        }
        else
        {
            Vector<float> add = new Vector<float>(bias);
            r0 += add;
            r1 += add;
            r2 += add;
            r3 += add;
        }

        r0.StoreUnsafe(ref c, at);
        r1.StoreUnsafe(ref c, at + (nuint)v);
        r2.StoreUnsafe(ref c, at + (nuint)(2 * v));
        r3.StoreUnsafe(ref c, at + (nuint)(3 * v));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Finish3(
        ref float c, nuint at, int v, bool accumulate, float bias,
        Vector<float> r0, Vector<float> r1, Vector<float> r2)
    {
        if (accumulate)
        {
            r0 += Vector.LoadUnsafe(ref c, at);
            r1 += Vector.LoadUnsafe(ref c, at + (nuint)v);
            r2 += Vector.LoadUnsafe(ref c, at + (nuint)(2 * v));
        }
        else
        {
            Vector<float> add = new Vector<float>(bias);
            r0 += add;
            r1 += add;
            r2 += add;
        }

        r0.StoreUnsafe(ref c, at);
        r1.StoreUnsafe(ref c, at + (nuint)v);
        r2.StoreUnsafe(ref c, at + (nuint)(2 * v));
    }
}
