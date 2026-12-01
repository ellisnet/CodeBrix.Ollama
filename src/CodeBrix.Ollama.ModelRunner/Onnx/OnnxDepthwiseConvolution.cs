using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Threading.Tasks;

namespace CodeBrix.Ollama.ModelRunner;

/// <summary>
/// A <c>Conv</c> in which every output channel reads exactly one input channel, at a stride of one: a short
/// filter slid along each row, computed directly from the weight as the graph stores it.
/// </summary>
/// <remarks>
/// <para>
/// THERE IS NO MATRIX TO MULTIPLY. With one input channel per group, the multiply path's reduction would be
/// only as long as the kernel and three of every four rows of its tile would be padding, so a depthwise layer
/// - which an audio decoder has in every residual block, over its longest sequences - is done here instead:
/// each output row is the sum of the kernel's taps, each tap one shifted copy of the input row scaled by one
/// weight.
/// </para>
/// <para>
/// THE ROW IS SPLIT AT THE PADDING. In the middle of the row every tap reads inside the input, so the sums are
/// taken a vector of output positions at a time, four vectors in flight, with no bounds to test; only the few
/// positions at either end, where a tap reaches into the padding, are done one at a time with a test on each
/// read. Each output is the sum of its taps in order, plus the bias.
/// </para>
/// <para>
/// Rows are spread over the threads, and a long row is cut into pieces when there are too few rows to keep
/// every thread busy.
/// </para>
/// </remarks>
internal static class OnnxDepthwiseConvolution
{
    /// <summary>The shortest piece a row is cut into for the sake of spreading it over threads.</summary>
    internal const int MinimumPiece = 4096;

    /// <summary>Computes the whole node.</summary>
    /// <param name="job">The run, whose weight is on the depthwise path.</param>
    internal static void Run(OnnxConvolutionJob job)
    {
        OnnxConvolutionWeight weight = job.Weight;
        int rows = job.Batch * weight.OutputChannels;
        int outputLength = job.OutputLength;
        long work = (long)rows * outputLength * weight.KernelLength;
        int threads = work >= OnnxGemm.ParallelThreshold ? job.Threads : 1;

        int pieces = 1;
        if (threads > 1 && rows < threads * 2)
        {
            pieces = Math.Max(1, Math.Min((threads * 2 + rows - 1) / rows, outputLength / MinimumPiece));
        }

        int pieceLength = (outputLength + pieces - 1) / pieces;
        int items = rows * pieces;
        if (threads <= 1 || items <= 1)
        {
            for (int i = 0; i < items; i++) Item(job, i, pieces, pieceLength);
            return;
        }

        Parallel.For(
            0, items, new ParallelOptions { MaxDegreeOfParallelism = threads },
            i => Item(job, i, pieces, pieceLength));
    }

    private static void Item(OnnxConvolutionJob job, int item, int pieces, int pieceLength)
    {
        int row = item / pieces;
        int piece = item - (row * pieces);
        int first = piece * pieceLength;
        int end = Math.Min(job.OutputLength, first + pieceLength);
        if (first < end) Row(job, row, first, end);
    }

    private static void Row(OnnxConvolutionJob job, int row, int first, int end)
    {
        OnnxConvolutionWeight weight = job.Weight;
        OnnxConvolutionSettings settings = weight.Settings;
        int kernel = weight.KernelLength;
        int dilation = settings.Dilation;
        int pad = settings.PadBegin;
        int length = job.Length;
        int channels = weight.OutputChannels;
        int batch = row / channels;
        int channel = row - (batch * channels);

        // One input channel per group, so the group IS the input channel.
        int input = ((batch * weight.InputChannels) + (channel / weight.OutputPerGroup)) * length;
        int output = row * job.OutputLength;
        int taps = channel * kernel;
        float bias = job.Bias == null ? 0f : job.Bias[channel];

        // Output position t reads input positions t - pad + k * dilation, all of them inside the input from
        // t = pad up to (but not including) length - reach + pad.
        long reach = (long)(kernel - 1) * dilation;
        int low = (int)Math.Clamp(pad, first, end);
        int high = (int)Math.Clamp(length - reach + pad, low, end);

        Edge(job, input, output, taps, bias, first, low);
        if (job.Kind == OnnxKernelKind.Scalar)
        {
            InteriorScalar(job, input, output, taps, bias, low, high);
        }
        else
        {
            InteriorVector(job, input, output, taps, bias, low, high);
        }

        Edge(job, input, output, taps, bias, high, end);
    }

    private static void Edge(
        OnnxConvolutionJob job, int input, int output, int taps, float bias, int first, int end)
    {
        float[] x = job.Input;
        float[] w = job.Weight.Direct;
        float[] y = job.Output;
        int kernel = job.Weight.KernelLength;
        int dilation = job.Weight.Settings.Dilation;
        int pad = job.Weight.Settings.PadBegin;
        int length = job.Length;
        for (int t = first; t < end; t++)
        {
            float sum = 0f;
            for (int k = 0; k < kernel; k++)
            {
                long at = (long)t - pad + ((long)k * dilation);
                if (at >= 0 && at < length) sum += w[taps + k] * x[input + (int)at];
            }

            y[output + t] = sum + bias;
        }
    }

    private static void InteriorScalar(
        OnnxConvolutionJob job, int input, int output, int taps, float bias, int first, int end)
    {
        float[] x = job.Input;
        float[] w = job.Weight.Direct;
        float[] y = job.Output;
        int kernel = job.Weight.KernelLength;
        int dilation = job.Weight.Settings.Dilation;
        int pad = job.Weight.Settings.PadBegin;
        for (int t = first; t < end; t++)
        {
            int at = input + t - pad;
            float sum = 0f;
            for (int k = 0; k < kernel; k++)
            {
                sum += w[taps + k] * x[at + (k * dilation)];
            }

            y[output + t] = sum + bias;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void InteriorVector(
        OnnxConvolutionJob job, int input, int output, int taps, float bias, int first, int end)
    {
        // Every read below is inside the input row: first is at least the padding and end is at most the
        // input's length less the kernel's reach plus the padding, which Row worked out.
        ref float x = ref MemoryMarshal.GetArrayDataReference(job.Input);
        ref float w = ref Unsafe.Add(ref MemoryMarshal.GetArrayDataReference(job.Weight.Direct), taps);
        ref float y = ref MemoryMarshal.GetArrayDataReference(job.Output);
        int kernel = job.Weight.KernelLength;
        int dilation = job.Weight.Settings.Dilation;
        int pad = job.Weight.Settings.PadBegin;
        int v = Vector<float>.Count;
        Vector<float> add = new Vector<float>(bias);

        int t = first;
        for (; t + (4 * v) <= end; t += 4 * v)
        {
            Vector<float> s0 = Vector<float>.Zero, s1 = Vector<float>.Zero;
            Vector<float> s2 = Vector<float>.Zero, s3 = Vector<float>.Zero;
            int at = input + t - pad;
            for (int k = 0; k < kernel; k++)
            {
                Vector<float> tap = new Vector<float>(Unsafe.Add(ref w, k));
                nuint from = (nuint)(at + (k * dilation));
                s0 = Vector.MultiplyAddEstimate(tap, Vector.LoadUnsafe(ref x, from), s0);
                s1 = Vector.MultiplyAddEstimate(tap, Vector.LoadUnsafe(ref x, from + (nuint)v), s1);
                s2 = Vector.MultiplyAddEstimate(tap, Vector.LoadUnsafe(ref x, from + (nuint)(2 * v)), s2);
                s3 = Vector.MultiplyAddEstimate(tap, Vector.LoadUnsafe(ref x, from + (nuint)(3 * v)), s3);
            }

            nuint to = (nuint)(output + t);
            (s0 + add).StoreUnsafe(ref y, to);
            (s1 + add).StoreUnsafe(ref y, to + (nuint)v);
            (s2 + add).StoreUnsafe(ref y, to + (nuint)(2 * v));
            (s3 + add).StoreUnsafe(ref y, to + (nuint)(3 * v));
        }

        for (; t + v <= end; t += v)
        {
            Vector<float> sum = Vector<float>.Zero;
            int at = input + t - pad;
            for (int k = 0; k < kernel; k++)
            {
                sum = Vector.MultiplyAddEstimate(
                    new Vector<float>(Unsafe.Add(ref w, k)), Vector.LoadUnsafe(ref x, (nuint)(at + (k * dilation))),
                    sum);
            }

            (sum + add).StoreUnsafe(ref y, (nuint)(output + t));
        }

        for (; t < end; t++)
        {
            int at = input + t - pad;
            float sum = 0f;
            for (int k = 0; k < kernel; k++)
            {
                sum += Unsafe.Add(ref w, k) * Unsafe.Add(ref x, at + (k * dilation));
            }

            Unsafe.Add(ref y, output + t) = sum + bias;
        }
    }
}
