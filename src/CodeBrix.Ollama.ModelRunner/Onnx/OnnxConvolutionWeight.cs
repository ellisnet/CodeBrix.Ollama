using System;
using System.Collections.Generic;
using System.Globalization;

namespace CodeBrix.Ollama.ModelRunner;

/// <summary>
/// A convolution's weight in the layout its arithmetic wants, together with the settings that layout was
/// worked out for.
/// </summary>
/// <remarks>
/// <para>
/// THE TWO OPERATORS STORE THEIR WEIGHTS DIFFERENTLY, and the difference is the whole of what is easy to get
/// wrong here. <c>Conv</c> stores [M, C/group, k] - output channels first. <c>ConvTranspose</c> stores
/// [C, M/group, k] - INPUT channels first. Both are read from those layouts exactly once, here, into the
/// layout <see cref="OnnxConvolutionPhase"/> describes, and nothing after this point knows which operator it
/// is running.
/// </para>
/// <para>
/// A DEPTHWISE <c>Conv</c> WITH A STRIDE OF ONE IS NOT PACKED AT ALL. When every output channel reads one input
/// channel there is nothing to multiply as a matrix: each output row is a short filter slid along one input
/// row, which <see cref="OnnxDepthwiseConvolution"/> does directly, vector by vector along the row, from the
/// weight as the graph stores it.
/// </para>
/// <para>
/// A constant weight is built once, when the model is loaded, and the stored layout is then let go; a weight
/// the graph computes is built again on every run from what the run computed.
/// </para>
/// </remarks>
internal sealed class OnnxConvolutionWeight
{
    private OnnxConvolutionWeight(
        OnnxConvolutionSettings settings, int inputChannels, int outputChannels, int kernelLength,
        float[] direct, OnnxConvolutionPhase[] phases, bool fillsBias)
    {
        Settings = settings;
        InputChannels = inputChannels;
        OutputChannels = outputChannels;
        KernelLength = kernelLength;
        InputPerGroup = inputChannels / settings.Group;
        OutputPerGroup = outputChannels / settings.Group;
        RowBlocks = (OutputPerGroup + OnnxConvolutionGemm.Rows - 1) / OnnxConvolutionGemm.Rows;
        Direct = direct;
        Phases = phases;
        FillsBias = fillsBias;
    }

    /// <summary>The node's settings.</summary>
    internal OnnxConvolutionSettings Settings { get; }

    /// <summary>How many channels the input must carry.</summary>
    internal int InputChannels { get; }

    /// <summary>How many channels the output carries.</summary>
    internal int OutputChannels { get; }

    /// <summary>The kernel's length, before dilation.</summary>
    internal int KernelLength { get; }

    /// <summary>How many input channels each group reads.</summary>
    internal int InputPerGroup { get; }

    /// <summary>How many output channels each group writes.</summary>
    internal int OutputPerGroup { get; }

    /// <summary>
    /// How many blocks of <see cref="OnnxConvolutionGemm.Rows"/> output channels a group's weight is packed in.
    /// </summary>
    internal int RowBlocks { get; }

    /// <summary>
    /// The weight as the graph stores it, [M, 1, k], when the depthwise path computes this node; otherwise
    /// <see langword="null"/>.
    /// </summary>
    internal float[] Direct { get; }

    /// <summary>The phases the multiply path computes, or <see langword="null"/> on the depthwise path.</summary>
    internal OnnxConvolutionPhase[] Phases { get; }

    /// <summary>
    /// Whether some output positions are reached by no tap at all, so that the output has to be filled with
    /// the bias before the phases write the positions they do reach. Only a <c>ConvTranspose</c> whose stride
    /// is longer than its kernel's reach has such positions.
    /// </summary>
    internal bool FillsBias { get; }

    /// <summary>
    /// Lays a weight out for the arithmetic, checking it against the node's settings.
    /// </summary>
    /// <param name="settings">The node's settings.</param>
    /// <param name="values">The weight's elements, in the layout the graph stores them in.</param>
    /// <param name="shape">The weight's shape.</param>
    /// <param name="fail">Builds the exception to throw for a weight that does not fit the node.</param>
    /// <returns>The weight, ready to run.</returns>
    internal static OnnxConvolutionWeight Create(
        OnnxConvolutionSettings settings, float[] values, long[] shape, Func<string, Exception> fail)
    {
        if (shape.Length != 3)
        {
            throw fail(
                "its weight is " + OnnxShape.Describe(shape) + ", and the one-dimensional " + settings.OpType
                + " takes a weight of rank 3");
        }

        long kernel = shape[2];
        if (kernel < 1)
        {
            throw fail("its weight " + OnnxShape.Describe(shape) + " has a kernel of length nought");
        }

        if (settings.KernelLength >= 0 && settings.KernelLength != kernel)
        {
            throw fail(
                "its kernel_shape is [" + settings.KernelLength.ToString(CultureInfo.InvariantCulture)
                + "] and its weight " + OnnxShape.Describe(shape) + " has a kernel of length "
                + kernel.ToString(CultureInfo.InvariantCulture));
        }

        int group = settings.Group;
        long inputChannels;
        long outputChannels;
        if (settings.Transposed)
        {
            // [C, M/group, k]: the input channels come first, and the second axis is per group.
            if (shape[0] % group != 0)
            {
                throw fail(
                    "its weight " + OnnxShape.Describe(shape) + " has " + shape[0].ToString(CultureInfo.InvariantCulture)
                    + " input channels, which a group of " + group.ToString(CultureInfo.InvariantCulture)
                    + " does not divide");
            }

            inputChannels = shape[0];
            outputChannels = shape[1] * group;
        }
        else
        {
            // [M, C/group, k]: the output channels come first, and the second axis is per group.
            if (shape[0] % group != 0)
            {
                throw fail(
                    "its weight " + OnnxShape.Describe(shape) + " has " + shape[0].ToString(CultureInfo.InvariantCulture)
                    + " output channels, which a group of " + group.ToString(CultureInfo.InvariantCulture)
                    + " does not divide");
            }

            inputChannels = shape[1] * group;
            outputChannels = shape[0];
        }

        long reach = (kernel - 1) * settings.Dilation;
        if (inputChannels > int.MaxValue || outputChannels > int.MaxValue || reach >= int.MaxValue)
        {
            throw fail(
                "its weight " + OnnxShape.Describe(shape) + " with a dilation of "
                + settings.Dilation.ToString(CultureInfo.InvariantCulture)
                + " describes more than this engine can index");
        }

        int length = (int)kernel;
        int inputs = (int)inputChannels;
        int outputs = (int)outputChannels;
        if (!settings.Transposed && inputs / group == 1 && settings.Stride == 1)
        {
            return new OnnxConvolutionWeight(settings, inputs, outputs, length, values, null, false);
        }

        return settings.Transposed
            ? Transposed(settings, values, inputs, outputs, length)
            : Forward(settings, values, inputs, outputs, length);
    }

    /// <summary>
    /// The length of the output for an input of a given length, as the specification's formula for this
    /// operator gives it.
    /// </summary>
    /// <param name="inputLength">The input's length.</param>
    /// <returns>
    /// The output's length; negative when the input is too short for the kernel to be placed on it at all.
    /// </returns>
    internal long OutputLength(int inputLength)
    {
        OnnxConvolutionSettings settings = Settings;
        long reach = ((long)KernelLength - 1) * settings.Dilation + 1;
        if (settings.Transposed)
        {
            return (long)settings.Stride * (inputLength - 1L) + settings.OutputPadding + reach
                - settings.PadBegin - settings.PadEnd;
        }

        long room = (long)inputLength + settings.PadBegin + settings.PadEnd - reach;
        return room < 0 ? -1 : (room / settings.Stride) + 1;
    }

    private static OnnxConvolutionWeight Forward(
        OnnxConvolutionSettings settings, float[] values, int inputs, int outputs, int length)
    {
        // One phase: every tap, each at its dilated position less the padding at the start, read at the
        // stride.
        int[] taps = new int[length];
        int[] offsets = new int[length];
        for (int k = 0; k < length; k++)
        {
            taps[k] = k;
            offsets[k] = (int)((long)k * settings.Dilation - settings.PadBegin);
        }

        OnnxConvolutionPhase phase = Pack(
            settings, values, inputs, outputs, length, taps, offsets, settings.Stride, 1, 0);
        return new OnnxConvolutionWeight(
            settings, inputs, outputs, length, null, new[] { phase }, false);
    }

    private static OnnxConvolutionWeight Transposed(
        OnnxConvolutionSettings settings, float[] values, int inputs, int outputs, int length)
    {
        // The taps sorted by the remainder of their dilated position: output position t (plus the padding at
        // the start) is reached through tap k from input position (t + pad - k * dilation) / stride, which is
        // a whole number exactly when the two remainders agree.
        int stride = settings.Stride;
        SortedDictionary<int, List<int>> byRemainder = new SortedDictionary<int, List<int>>();
        for (int k = 0; k < length; k++)
        {
            int remainder = (int)(((long)k * settings.Dilation) % stride);
            if (!byRemainder.TryGetValue(remainder, out List<int> taps))
            {
                taps = new List<int>();
                byRemainder.Add(remainder, taps);
            }

            taps.Add(k);
        }

        List<OnnxConvolutionPhase> phases = new List<OnnxConvolutionPhase>(byRemainder.Count);
        foreach (KeyValuePair<int, List<int>> entry in byRemainder)
        {
            int remainder = entry.Key;
            int[] taps = entry.Value.ToArray();
            int[] offsets = new int[taps.Length];
            for (int j = 0; j < taps.Length; j++)
            {
                // Column q of this phase is output position q * stride + remainder - pad, and tap k reaches it
                // from input position q - (k * dilation - remainder) / stride.
                offsets[j] = (int)-(((long)taps[j] * settings.Dilation - remainder) / stride);
            }

            phases.Add(Pack(
                settings, values, inputs, outputs, length, taps, offsets, 1, stride,
                remainder - settings.PadBegin));
        }

        // A stride longer than the kernel's reach leaves remainders no tap reaches, and those positions are
        // the bias alone.
        return new OnnxConvolutionWeight(
            settings, inputs, outputs, length, null, phases.ToArray(), byRemainder.Count < stride);
    }

    private static OnnxConvolutionPhase Pack(
        OnnxConvolutionSettings settings, float[] values, int inputs, int outputs, int length, int[] taps,
        int[] offsets, int inputStride, int outputStride, int outputOffset)
    {
        const int Rows = OnnxConvolutionGemm.Rows;
        int group = settings.Group;
        int inputPerGroup = inputs / group;
        int outputPerGroup = outputs / group;
        int rowBlocks = (outputPerGroup + Rows - 1) / Rows;
        int reduction = checked(inputPerGroup * taps.Length);
        float[] packed = new float[checked(group * rowBlocks * reduction * Rows)];

        for (int g = 0; g < group; g++)
        {
            for (int block = 0; block < rowBlocks; block++)
            {
                int target = (g * rowBlocks + block) * reduction * Rows;
                int rows = Math.Min(Rows, outputPerGroup - block * Rows);
                for (int c = 0; c < inputPerGroup; c++)
                {
                    for (int j = 0; j < taps.Length; j++)
                    {
                        int at = target + ((c * taps.Length) + j) * Rows;
                        for (int r = 0; r < rows; r++)
                        {
                            int o = block * Rows + r;
                            packed[at + r] = settings.Transposed
                                ? values[(((g * inputPerGroup) + c) * outputPerGroup + o) * length + taps[j]]
                                : values[(((g * outputPerGroup) + o) * inputPerGroup + c) * length + taps[j]];
                        }
                    }
                }
            }
        }

        return new OnnxConvolutionPhase(inputStride, offsets, outputStride, outputOffset, packed, reduction);
    }
}
