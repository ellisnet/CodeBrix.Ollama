using System;
using System.IO;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Threading;
using System.Threading.Tasks;

namespace CodeBrix.Ollama.ModelManager; //was previously: conversion/qwen3tts.py@b12891;

/// <summary>
/// Folds Qwen3-TTS's text projection into its text embedding table: every row <c>E</c> of the table becomes
/// <c>fc2(act(fc1(E)))</c>, computed in 32-bit floats, which is what the inference engine's converter writes as
/// the first rows of the backbone's <c>token_embd</c>.
/// </summary>
/// <remarks>
/// <para>
/// The reference model applies the projection to every text row it looks up, and the projection is used for
/// nothing else, so applying it once to the whole table at conversion time and keeping only the result is exact -
/// the engine then reads a projected row straight out of the table. That costs two matrix products the size of
/// the whole vocabulary (151,936 rows of 2,048 for the 1.7B models), roughly 1.3 x 10^12 multiply-adds.
/// </para>
/// <para>
/// THE TABLE IS NEVER HELD WHOLE. It is read, projected and written a block of rows at a time; the two weight
/// matrices are the only large thing kept, packed once into panels of sixteen output columns so that the inner
/// loop reads them in order. The blocks are spread over every core.
/// </para>
/// <para>
/// THE ARITHMETIC is single precision, like the engine converter's, with each output summed in input order with
/// fused multiply-adds and the bias added last, and <c>silu(x) = x / (1 + exp(-x))</c> with the exponential the
/// engine converter's tensor library uses (<see cref="TorchSingleExp"/>). The engine's converter does the products
/// through its tensor library's own matrix kernels, whose summation order is that library's business, so the two
/// results agree to within single-precision rounding rather than bit for bit; once narrowed to bfloat16, 99.96% of
/// the values of the published Base checkpoint's text rows came out identical to the engine's conversion, and 94%
/// of the rest one bfloat16 step apart.
/// </para>
/// </remarks>
internal static class Qwen3TtsTextProjectionFold
{
    /// <summary>How many output columns one packed panel holds.</summary>
    internal const int PanelWidth = 16;

    /// <summary>How many rows one micro-kernel call produces.</summary>
    private const int KernelRows = 4;

    /// <summary>How many rows one parallel task computes.</summary>
    private const int TaskRows = 16;

    /// <summary>How many table rows are read, projected and written together.</summary>
    private const int BlockRows = 1024;

    /// <summary>Whether an activation is one the fold implements.</summary>
    /// <param name="activation">The <c>hidden_act</c> the configuration names.</param>
    /// <returns><see langword="true"/> for <c>silu</c> and <c>relu</c>.</returns>
    internal static bool IsSupportedActivation(string activation)
    {
        return string.Equals(activation, "silu", StringComparison.Ordinal)
            || string.Equals(activation, "relu", StringComparison.Ordinal);
    }

    /// <summary>
    /// Packs a linear layer's weight - torch's <c>[out, in]</c>, row-major - into panels of
    /// <see cref="PanelWidth"/> output columns: <c>packed[panel][k][c] = weight[panel * 16 + c][k]</c>, with the
    /// columns past <paramref name="outFeatures"/> in the last panel left at zero.
    /// </summary>
    /// <param name="weight">The weight.</param>
    /// <param name="outFeatures">Its row count.</param>
    /// <param name="inFeatures">Its column count.</param>
    /// <returns>The packed weight.</returns>
    internal static float[] Pack(float[] weight, int outFeatures, int inFeatures)
    {
        int panels = (outFeatures + PanelWidth - 1) / PanelWidth;
        var packed = new float[(long)panels * inFeatures * PanelWidth];
        for (int o = 0; o < outFeatures; o++)
        {
            int panel = o / PanelWidth;
            int column = o % PanelWidth;
            long baseIndex = (long)panel * inFeatures * PanelWidth + column;
            long source = (long)o * inFeatures;
            for (int k = 0; k < inFeatures; k++)
            {
                packed[baseIndex + (long)k * PanelWidth] = weight[source + k];
            }
        }

        return packed;
    }

    /// <summary>
    /// Computes <c>output = act(input x weight^T + bias)</c> for a block of rows, where the weight was packed with
    /// <see cref="Pack"/>.
    /// </summary>
    /// <param name="input">The rows, <paramref name="rows"/> of <paramref name="inFeatures"/> values.</param>
    /// <param name="rows">How many rows; a multiple of four (pad with zero rows).</param>
    /// <param name="inFeatures">The input width.</param>
    /// <param name="packed">The packed weight.</param>
    /// <param name="outFeatures">The output width.</param>
    /// <param name="bias">The bias, <paramref name="outFeatures"/> values.</param>
    /// <param name="activation"><c>silu</c>, <c>relu</c>, or <see langword="null"/> for none.</param>
    /// <param name="output">Receives the rows, <paramref name="rows"/> of <paramref name="outFeatures"/> values.</param>
    internal static void Linear(float[] input, int rows, int inFeatures, float[] packed, int outFeatures,
        float[] bias, string activation, float[] output)
    {
        if (rows % KernelRows != 0)
        {
            throw new ArgumentException("The row count must be a multiple of " + KernelRows + ".", nameof(rows));
        }

        bool silu = string.Equals(activation, "silu", StringComparison.Ordinal);
        bool relu = string.Equals(activation, "relu", StringComparison.Ordinal);
        int panels = (outFeatures + PanelWidth - 1) / PanelWidth;
        int tasks = (rows + TaskRows - 1) / TaskRows;
        Parallel.For(0, tasks, task =>
        {
            Span<float> tile = stackalloc float[KernelRows * PanelWidth];
            int first = task * TaskRows;
            int last = Math.Min(rows, first + TaskRows);
            for (int panel = 0; panel < panels; panel++)
            {
                int column0 = panel * PanelWidth;
                int width = Math.Min(PanelWidth, outFeatures - column0);
                for (int row = first; row < last; row += KernelRows)
                {
                    MultiplyTile(input, row, inFeatures, packed, (long)panel * inFeatures * PanelWidth, tile);
                    for (int r = 0; r < KernelRows; r++)
                    {
                        long target = (long)(row + r) * outFeatures + column0;
                        for (int c = 0; c < width; c++)
                        {
                            float value = tile[r * PanelWidth + c] + bias[column0 + c];
                            if (silu)
                            {
                                value = value / (1f + TorchSingleExp.Exp(-value));
                            }
                            else if (relu)
                            {
                                value = value > 0f ? value : 0f;
                            }

                            output[target + c] = value;
                        }
                    }
                }
            }
        });
    }

    /// <summary>
    /// Streams the folded table into the file being written: the text rows, projected a block at a time, then the
    /// rows of a second table appended under them.
    /// </summary>
    /// <param name="destination">The GGUF file being written.</param>
    /// <param name="targetType">The ggml type to write.</param>
    /// <param name="reader">The checkpoint.</param>
    /// <param name="embedding">The text embedding table, <c>[rows, inFeatures]</c>.</param>
    /// <param name="fc1">The first layer's packed weight.</param>
    /// <param name="fc1Bias">The first layer's bias.</param>
    /// <param name="hiddenFeatures">The first layer's output width.</param>
    /// <param name="fc2">The second layer's packed weight.</param>
    /// <param name="fc2Bias">The second layer's bias.</param>
    /// <param name="outFeatures">The second layer's output width, which is the table's width.</param>
    /// <param name="activation">The activation between the two layers.</param>
    /// <param name="appended">The table whose rows follow the projected ones, already <paramref name="outFeatures"/> wide.</param>
    /// <param name="cancellationToken">A token that cancels the write.</param>
    /// <returns>A task that completes when every row has been written.</returns>
    internal static async Task WriteAsync(Stream destination, GgufTensorType targetType, ICheckpointReader reader,
        CheckpointTensor embedding, float[] fc1, float[] fc1Bias, int hiddenFeatures, float[] fc2,
        float[] fc2Bias, int outFeatures, string activation, CheckpointTensor appended,
        CancellationToken cancellationToken)
    {
        long rows = embedding.Shape[0];
        int inFeatures = (int)embedding.Shape[1];
        int sourceWidth = CheckpointDataTypes.GetByteWidth(embedding.DataType);
        var sourceBytes = new byte[(long)BlockRows * inFeatures * sourceWidth];
        var input = new float[(long)BlockRows * inFeatures];
        var hidden = new float[(long)BlockRows * hiddenFeatures];
        var output = new float[(long)BlockRows * outFeatures];

        using (Stream values = await reader.OpenTensorAsync(embedding, cancellationToken).ConfigureAwait(false))
        {
            for (long start = 0; start < rows; start += BlockRows)
            {
                cancellationToken.ThrowIfCancellationRequested();
                int count = (int)Math.Min(BlockRows, rows - start);
                int padded = (count + KernelRows - 1) / KernelRows * KernelRows;
                int bytes = count * inFeatures * sourceWidth;
                await values.ReadExactlyAsync(new Memory<byte>(sourceBytes, 0, bytes), cancellationToken)
                    .ConfigureAwait(false);
                TensorDataConverter.Decode(new ReadOnlySpan<byte>(sourceBytes, 0, bytes), embedding.DataType,
                    new Span<float>(input, 0, count * inFeatures));
                Array.Clear(input, count * inFeatures, (padded - count) * inFeatures);

                Linear(input, padded, inFeatures, fc1, hiddenFeatures, fc1Bias, activation, hidden);
                Linear(hidden, padded, hiddenFeatures, fc2, outFeatures, fc2Bias, null, output);
                await TensorDataConverter.WriteAsync(destination, targetType,
                    new ReadOnlyMemory<float>(output, 0, count * outFeatures), cancellationToken).ConfigureAwait(false);
            }
        }

        using (Stream values = await reader.OpenTensorAsync(appended, cancellationToken).ConfigureAwait(false))
        {
            await TensorDataConverter.ConvertAsync(values, destination, appended.DataType, targetType,
                appended.ElementCount, 0, appended.Shape[0], cancellationToken).ConfigureAwait(false);
        }
    }

    /// <summary>
    /// Multiplies four rows of the input by one packed panel, leaving a 4 x 16 tile of sums. The callers
    /// guarantee every index: <see cref="Linear"/> checks the row count and sizes come from the packed weight.
    /// </summary>
    private static void MultiplyTile(float[] input, int row, int inFeatures, float[] packed, long panelStart,
        Span<float> tile)
    {
        Vector128<float> c00 = Vector128<float>.Zero, c01 = Vector128<float>.Zero;
        Vector128<float> c02 = Vector128<float>.Zero, c03 = Vector128<float>.Zero;
        Vector128<float> c10 = Vector128<float>.Zero, c11 = Vector128<float>.Zero;
        Vector128<float> c12 = Vector128<float>.Zero, c13 = Vector128<float>.Zero;
        Vector128<float> c20 = Vector128<float>.Zero, c21 = Vector128<float>.Zero;
        Vector128<float> c22 = Vector128<float>.Zero, c23 = Vector128<float>.Zero;
        Vector128<float> c30 = Vector128<float>.Zero, c31 = Vector128<float>.Zero;
        Vector128<float> c32 = Vector128<float>.Zero, c33 = Vector128<float>.Zero;

        ref float inputStart = ref MemoryMarshal.GetArrayDataReference(input);
        ref float a0 = ref Unsafe.Add(ref inputStart, (nint)row * inFeatures);
        ref float a1 = ref Unsafe.Add(ref a0, inFeatures);
        ref float a2 = ref Unsafe.Add(ref a1, inFeatures);
        ref float a3 = ref Unsafe.Add(ref a2, inFeatures);
        ref float b = ref Unsafe.Add(ref MemoryMarshal.GetArrayDataReference(packed), (nint)panelStart);

        for (int k = 0; k < inFeatures; k++)
        {
            nuint offset = (nuint)k * PanelWidth;
            Vector128<float> b0 = Vector128.LoadUnsafe(ref b, offset);
            Vector128<float> b1 = Vector128.LoadUnsafe(ref b, offset + 4);
            Vector128<float> b2 = Vector128.LoadUnsafe(ref b, offset + 8);
            Vector128<float> b3 = Vector128.LoadUnsafe(ref b, offset + 12);

            Vector128<float> x = Vector128.Create(Unsafe.Add(ref a0, k));
            c00 = Vector128.FusedMultiplyAdd(x, b0, c00);
            c01 = Vector128.FusedMultiplyAdd(x, b1, c01);
            c02 = Vector128.FusedMultiplyAdd(x, b2, c02);
            c03 = Vector128.FusedMultiplyAdd(x, b3, c03);

            x = Vector128.Create(Unsafe.Add(ref a1, k));
            c10 = Vector128.FusedMultiplyAdd(x, b0, c10);
            c11 = Vector128.FusedMultiplyAdd(x, b1, c11);
            c12 = Vector128.FusedMultiplyAdd(x, b2, c12);
            c13 = Vector128.FusedMultiplyAdd(x, b3, c13);

            x = Vector128.Create(Unsafe.Add(ref a2, k));
            c20 = Vector128.FusedMultiplyAdd(x, b0, c20);
            c21 = Vector128.FusedMultiplyAdd(x, b1, c21);
            c22 = Vector128.FusedMultiplyAdd(x, b2, c22);
            c23 = Vector128.FusedMultiplyAdd(x, b3, c23);

            x = Vector128.Create(Unsafe.Add(ref a3, k));
            c30 = Vector128.FusedMultiplyAdd(x, b0, c30);
            c31 = Vector128.FusedMultiplyAdd(x, b1, c31);
            c32 = Vector128.FusedMultiplyAdd(x, b2, c32);
            c33 = Vector128.FusedMultiplyAdd(x, b3, c33);
        }

        c00.CopyTo(tile.Slice(0, 4));
        c01.CopyTo(tile.Slice(4, 4));
        c02.CopyTo(tile.Slice(8, 4));
        c03.CopyTo(tile.Slice(12, 4));
        c10.CopyTo(tile.Slice(16, 4));
        c11.CopyTo(tile.Slice(20, 4));
        c12.CopyTo(tile.Slice(24, 4));
        c13.CopyTo(tile.Slice(28, 4));
        c20.CopyTo(tile.Slice(32, 4));
        c21.CopyTo(tile.Slice(36, 4));
        c22.CopyTo(tile.Slice(40, 4));
        c23.CopyTo(tile.Slice(44, 4));
        c30.CopyTo(tile.Slice(48, 4));
        c31.CopyTo(tile.Slice(52, 4));
        c32.CopyTo(tile.Slice(56, 4));
        c33.CopyTo(tile.Slice(60, 4));
    }
}
