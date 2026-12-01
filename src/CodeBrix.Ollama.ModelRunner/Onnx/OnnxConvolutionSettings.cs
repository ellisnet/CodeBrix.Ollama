using System;
using System.Globalization;

namespace CodeBrix.Ollama.ModelRunner;

/// <summary>
/// What a <c>Conv</c> or <c>ConvTranspose</c> node's attributes settled when the model was loaded: the stride,
/// the dilation, the padding at each end, the number of groups and - for the transposed form - the extra
/// length at the end of the output.
/// </summary>
/// <remarks>
/// <para>
/// ONLY THE ONE-DIMENSIONAL FORM IS IMPLEMENTED: an input of [N, C, L], which is what an audio decoder is made
/// of. A node whose weight, kernel shape or other attributes say it slides over two or more axes is REFUSED
/// here, by name, rather than accepted and then failed on its first run.
/// </para>
/// <para>
/// <c>auto_pad</c> is implemented for NOTSET, where the padding is the one <c>pads</c> states, and for VALID,
/// where there is none. SAME_UPPER and SAME_LOWER are refused by name: the specification describes them in
/// words rather than by a formula, and runtimes have not always agreed on what those words mean once a
/// dilation or the transposed form is involved, so a graph that asks for one would be run under a guessed
/// meaning. <c>output_shape</c> on the transposed form, which derives the padding the same way, is refused
/// for the same reason. Every exporter this engine was built for writes the padding out explicitly.
/// </para>
/// </remarks>
internal sealed class OnnxConvolutionSettings
{
    /// <summary>
    /// Creates settings from numbers already checked. A node's settings come from <see cref="Read"/>, which is
    /// where everything this engine does not implement is refused.
    /// </summary>
    /// <param name="transposed">Whether this is <c>ConvTranspose</c>.</param>
    /// <param name="kernelLength">The kernel length <c>kernel_shape</c> states, or -1.</param>
    /// <param name="stride">The stride, one or more.</param>
    /// <param name="dilation">The dilation, one or more.</param>
    /// <param name="padBegin">The padding at the start, nought or more.</param>
    /// <param name="padEnd">The padding at the end, nought or more.</param>
    /// <param name="group">The number of groups, one or more.</param>
    /// <param name="outputPadding">For the transposed form, the output padding; nought otherwise.</param>
    internal OnnxConvolutionSettings(
        bool transposed, long kernelLength, int stride, int dilation, int padBegin, int padEnd, int group,
        int outputPadding)
    {
        Transposed = transposed;
        KernelLength = kernelLength;
        Stride = stride;
        Dilation = dilation;
        PadBegin = padBegin;
        PadEnd = padEnd;
        Group = group;
        OutputPadding = outputPadding;
    }

    /// <summary>Whether this is <c>ConvTranspose</c> rather than <c>Conv</c>.</summary>
    internal bool Transposed { get; }

    /// <summary>The kernel length <c>kernel_shape</c> states, or -1 when the node leaves it to the weight.</summary>
    internal long KernelLength { get; }

    /// <summary>The stride along the one spatial axis.</summary>
    internal int Stride { get; }

    /// <summary>The distance between two taps of the kernel along the one spatial axis.</summary>
    internal int Dilation { get; }

    /// <summary>The padding at the start of the axis.</summary>
    internal int PadBegin { get; }

    /// <summary>The padding at the end of the axis.</summary>
    internal int PadEnd { get; }

    /// <summary>How many groups the channels are divided into.</summary>
    internal int Group { get; }

    /// <summary>For the transposed form, how many more positions the output has at its end; nought otherwise.</summary>
    internal int OutputPadding { get; }

    /// <summary>Names the operator this node is, for a message.</summary>
    internal string OpType => Transposed ? "ConvTranspose" : "Conv";

    /// <summary>
    /// Reads and checks a node's attributes, refusing everything this engine does not implement.
    /// </summary>
    /// <param name="context">The node as the file has it.</param>
    /// <param name="transposed">Whether the node is <c>ConvTranspose</c>.</param>
    /// <returns>The settings.</returns>
    /// <exception cref="ModelLoadException">The node asks for something this engine does not implement.</exception>
    internal static OnnxConvolutionSettings Read(OnnxNodeLoadContext context, bool transposed)
    {
        long[] kernelShape = context.Ints("kernel_shape");
        long[] strides = context.Ints("strides");
        long[] dilations = context.Ints("dilations");
        long[] pads = context.Ints("pads");
        long[] outputPadding = transposed ? context.Ints("output_padding") : Array.Empty<long>();

        RequireOneDimensional(context, kernelShape, strides, dilations, pads, outputPadding);

        if (transposed && context.HasAttribute("output_shape"))
        {
            throw context.Refuse(
                "it carries output_shape, which this engine does not implement: the padding it implies is"
                + " not stated exactly enough by the specification to compute the same answer every other"
                + " runtime does. State the padding in pads instead");
        }

        string autoPad = context.Text("auto_pad") ?? "NOTSET";
        bool valid;
        switch (autoPad)
        {
            case "NOTSET":
                valid = false;
                break;
            case "VALID":
                valid = true;
                break;
            case "SAME_UPPER":
            case "SAME_LOWER":
                throw context.Refuse(
                    "its auto_pad is " + autoPad + ", which this engine does not implement; it implements"
                    + " NOTSET, with the padding stated in pads, and VALID");
            default:
                throw context.Refuse(
                    "its auto_pad is '" + autoPad + "', which is not one the specification defines");
        }

        long kernelLength = kernelShape.Length == 0 ? -1 : kernelShape[0];
        if (kernelShape.Length != 0 && kernelLength < 1)
        {
            throw context.Refuse("its kernel_shape is " + Spell(kernelShape) + "; a kernel is at least one long");
        }

        int stride = Positive(context, "strides", strides);
        int dilation = Positive(context, "dilations", dilations);

        int padBegin = 0;
        int padEnd = 0;
        if (pads.Length != 0)
        {
            if (pads[0] < 0 || pads[1] < 0 || pads[0] > int.MaxValue || pads[1] > int.MaxValue)
            {
                throw context.Refuse(
                    "its pads are " + Spell(pads) + "; this engine implements padding of nought or more");
            }

            if (valid && (pads[0] != 0 || pads[1] != 0))
            {
                throw context.Refuse(
                    "it carries both auto_pad VALID and the pads " + Spell(pads)
                    + ", which the specification does not allow together");
            }

            padBegin = (int)pads[0];
            padEnd = (int)pads[1];
        }

        long group = context.Int("group", 1);
        if (group < 1 || group > int.MaxValue)
        {
            throw context.Refuse(
                "its group is " + group.ToString(CultureInfo.InvariantCulture) + "; it must be one or more");
        }

        int extra = 0;
        if (outputPadding.Length != 0)
        {
            if (outputPadding[0] < 0 || outputPadding[0] > int.MaxValue)
            {
                throw context.Refuse(
                    "its output_padding is " + Spell(outputPadding) + "; it must be nought or more");
            }

            if (outputPadding[0] >= stride && outputPadding[0] >= dilation)
            {
                throw context.Refuse(
                    "its output_padding is " + Spell(outputPadding) + " with a stride of "
                    + stride.ToString(CultureInfo.InvariantCulture) + " and a dilation of "
                    + dilation.ToString(CultureInfo.InvariantCulture)
                    + "; the specification requires it to be less than one or the other");
            }

            extra = (int)outputPadding[0];
        }

        return new OnnxConvolutionSettings(
            transposed, kernelLength, stride, dilation, padBegin, padEnd, (int)group, extra);
    }

    private static void RequireOneDimensional(
        OnnxNodeLoadContext context, long[] kernelShape, long[] strides, long[] dilations, long[] pads,
        long[] outputPadding)
    {
        // The number of spatial axes is said in several places and they have to agree. The weight is the most
        // reliable of them, because a graph cannot run without one; the attributes are checked against it
        // when it is a constant and against each other when it is not.
        int axes = -1;
        string source = null;
        OnnxValue weight = context.Initializer(1);
        if (weight != null)
        {
            if (weight.Rank < 3)
            {
                throw context.Refuse(
                    "its weight is " + OnnxShape.Describe(weight.Shape) + "; a convolution weight has two"
                    + " channel axes and then one axis per spatial axis");
            }

            axes = weight.Rank - 2;
            source = "its weight, of rank " + weight.Rank.ToString(CultureInfo.InvariantCulture) + ", says "
                + axes.ToString(CultureInfo.InvariantCulture);
        }

        Agree(context, ref axes, ref source, "kernel_shape", kernelShape.Length);
        Agree(context, ref axes, ref source, "strides", strides.Length);
        Agree(context, ref axes, ref source, "dilations", dilations.Length);
        Agree(context, ref axes, ref source, "output_padding", outputPadding.Length);
        if (pads.Length % 2 != 0)
        {
            throw context.Refuse(
                "its pads list " + pads.Length.ToString(CultureInfo.InvariantCulture)
                + " values; it holds a beginning and an end for every spatial axis");
        }

        Agree(context, ref axes, ref source, "pads", pads.Length / 2);

        if (axes < 0)
        {
            throw context.Refuse(
                "its weight is computed and it carries no kernel_shape, so how many axes it slides over cannot"
                + " be known while the model is loaded; this engine implements the one-dimensional "
                + context.OpType + " and checks that at load. Give the node its kernel_shape");
        }

        if (axes != 1)
        {
            throw context.Refuse(
                "it slides over " + axes.ToString(CultureInfo.InvariantCulture) + " spatial axes ("
                + source + "), and this engine implements the one-dimensional " + context.OpType
                + " only, over an input of [N, C, L]");
        }
    }

    private static void Agree(
        OnnxNodeLoadContext context, ref int axes, ref string source, string name, int length)
    {
        if (length == 0) return;

        if (axes < 0)
        {
            axes = length;
            source = "its " + name + " says " + length.ToString(CultureInfo.InvariantCulture);
            return;
        }

        if (axes != length)
        {
            throw context.Refuse(
                "its " + name + " says " + length.ToString(CultureInfo.InvariantCulture)
                + " spatial axes and " + source + "; they must agree");
        }
    }

    private static int Positive(OnnxNodeLoadContext context, string name, long[] values)
    {
        if (values.Length == 0) return 1;

        if (values[0] < 1 || values[0] > int.MaxValue)
        {
            throw context.Refuse("its " + name + " is " + Spell(values) + "; it must be one or more");
        }

        return (int)values[0];
    }

    private static string Spell(long[] values) => OnnxShape.Describe(values);
}
