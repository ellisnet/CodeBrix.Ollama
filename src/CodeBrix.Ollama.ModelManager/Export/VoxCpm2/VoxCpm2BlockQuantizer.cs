using System;
using System.Threading.Tasks;

namespace CodeBrix.Ollama.ModelManager;

/// <summary>
/// Quantizes a linear layer's weight into the layout of the contributed <c>MatMulNBits</c> operator at EIGHT
/// bits, symmetrically, in blocks of <see cref="BlockSize"/> values down the reduction - the weight format the
/// VoxCPM2 export stores the four transformer stacks in.
/// </summary>
/// <remarks>
/// <para>
/// THE LAYOUT IS THE OPERATOR'S. The weight <c>W</c> is <c>[N, K]</c> - PyTorch's <c>[out, in]</c>, which is
/// already the operator's column order - and each row is cut into <c>ceil(K / 32)</c> blocks. <c>B</c> is
/// <c>[N, blocks, 32]</c> unsigned bytes, one value per byte at eight bits, and <c>scales</c> is
/// <c>[N, blocks]</c> single-precision values. No zero point is stored: the operator's default for eight bits is
/// 128, the middle of the range, which is what makes the format symmetric. A runtime turns a byte back into
/// <c>(q - 128) * scale</c>.
/// </para>
/// <para>
/// EACH BLOCK'S SCALE IS ITS LARGEST MAGNITUDE OVER 127, so the largest value in the block lands exactly on
/// <c>+127</c> or <c>-127</c> and every other value is rounded to the nearest of the 255 levels between them,
/// halves to even; the byte <c>0</c> (-128) is never written. A block of noughts has a scale of nought and stores
/// 128 throughout. When <c>K</c> is not a multiple of the block size the last block is padded with 128, which
/// decodes to nought and which the operator does not read in any case.
/// </para>
/// <para>
/// The error of a value is at most half a level, <c>max|w| / 254</c> of its own block - for a bfloat16 weight,
/// which itself keeps eight significant bits, about the same as the rounding it already carries.
/// </para>
/// </remarks>
internal static class VoxCpm2BlockQuantizer
{
    /// <summary>The bits each value keeps.</summary>
    internal const int Bits = 8;

    /// <summary>How many values share one scale.</summary>
    internal const int BlockSize = 32;

    /// <summary>The zero point the operator assumes when none is stored.</summary>
    internal const int ZeroPoint = 128;

    /// <summary>The largest level on either side of the zero point.</summary>
    internal const int Levels = 127;

    /// <summary>How many rows one parallel task quantizes.</summary>
    private const int RowsPerTask = 64;

    /// <summary>The number of blocks a reduction of <paramref name="k"/> values is cut into.</summary>
    internal static int BlockCount(int k) => (k + BlockSize - 1) / BlockSize;

    /// <summary>
    /// Quantizes rows of a weight into a packed buffer and its scales.
    /// </summary>
    /// <param name="weight">The weight, <c>[rows, k]</c> in row-major order.</param>
    /// <param name="rows">The number of rows: the layer's output width.</param>
    /// <param name="k">The reduction: the layer's input width.</param>
    /// <param name="packed">Receives <c>rows * BlockCount(k) * BlockSize</c> bytes, starting at <paramref name="packedOffset"/>.</param>
    /// <param name="packedOffset">Where in <paramref name="packed"/> the first row goes.</param>
    /// <param name="scales">Receives <c>rows * BlockCount(k)</c> scales, starting at <paramref name="scalesOffset"/>.</param>
    /// <param name="scalesOffset">Where in <paramref name="scales"/> the first row's scales go.</param>
    internal static void Quantize(float[] weight, int rows, int k, byte[] packed, long packedOffset, float[] scales,
        long scalesOffset)
    {
        if (weight == null)
        {
            throw new ArgumentNullException(nameof(weight));
        }

        if (packed == null)
        {
            throw new ArgumentNullException(nameof(packed));
        }

        if (scales == null)
        {
            throw new ArgumentNullException(nameof(scales));
        }

        if (rows < 0 || k <= 0 || (long)rows * k != weight.LongLength)
        {
            throw new ArgumentException("The weight holds " + weight.LongLength + " values, not " + rows + " rows of " +
                k + ".", nameof(weight));
        }

        int blocks = BlockCount(k);
        if (packedOffset < 0 || packedOffset + ((long)rows * blocks * BlockSize) > packed.LongLength
            || scalesOffset < 0 || scalesOffset + ((long)rows * blocks) > scales.LongLength)
        {
            throw new ArgumentException("The output buffers are too small for " + rows + " rows of " + blocks +
                " blocks.");
        }

        int tasks = (rows + RowsPerTask - 1) / RowsPerTask;
        Parallel.For(0, tasks, task =>
        {
            int first = task * RowsPerTask;
            int last = Math.Min(rows, first + RowsPerTask);
            for (int row = first; row < last; row++)
            {
                QuantizeRow(weight, (long)row * k, k, blocks, packed, packedOffset + ((long)row * blocks * BlockSize),
                    scales, scalesOffset + ((long)row * blocks));
            }
        });
    }

    /// <summary>Turns one stored byte back into the value it stands for, as the operator does.</summary>
    internal static float Dequantize(byte value, float scale) => (value - ZeroPoint) * scale;

    private static void QuantizeRow(float[] weight, long start, int k, int blocks, byte[] packed, long packedStart,
        float[] scales, long scalesStart)
    {
        for (int block = 0; block < blocks; block++)
        {
            int first = block * BlockSize;
            int length = Math.Min(BlockSize, k - first);
            float largest = 0f;
            for (int i = 0; i < length; i++)
            {
                float magnitude = Math.Abs(weight[start + first + i]);
                if (magnitude > largest)
                {
                    largest = magnitude;
                }
            }

            float scale = largest / Levels;
            scales[scalesStart + block] = scale;
            long target = packedStart + ((long)block * BlockSize);
            for (int i = 0; i < BlockSize; i++)
            {
                if (i >= length || scale == 0f)
                {
                    packed[target + i] = ZeroPoint;
                    continue;
                }

                double level = Math.Round((double)weight[start + first + i] / scale, MidpointRounding.ToEven);
                if (level > Levels)
                {
                    level = Levels;
                }
                else if (level < -Levels)
                {
                    level = -Levels;
                }

                packed[target + i] = (byte)((int)level + ZeroPoint);
            }
        }
    }
}
