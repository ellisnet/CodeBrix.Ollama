namespace CodeBrix.Ollama.ModelRunner;

/// <summary>
/// <c>Conv</c>: a one-dimensional convolution - strided, dilated, padded and grouped - of an [N, C, L] input
/// by an [M, C/group, k] weight, with an optional bias of M.
/// </summary>
/// <remarks>
/// <para>
/// Output position t of output channel m is the bias of m plus, over the input channels of m's group and the
/// taps of the kernel, weight[m, c, k] times input[c, t * stride + k * dilation - pads[0]], where a position
/// outside the input reads as nought. The output is (L + pads[0] + pads[1] - ((k - 1) * dilation + 1)) /
/// stride + 1 positions long, rounded down; an input too short to place the kernel on at all fails the run.
/// </para>
/// <para>
/// THE ONE-DIMENSIONAL FORM ONLY. A node that slides over two or more axes is refused when the model is
/// loaded, as is auto_pad SAME_UPPER or SAME_LOWER; <see cref="OnnxConvolutionSettings"/> says why. A depthwise
/// node at a stride of one is computed directly along each row; everything else is a matrix multiply over a
/// panel gathered from the input a block at a time - <see cref="OnnxConvolution"/> has the whole of it.
/// </para>
/// </remarks>
internal sealed class OnnxConvKernel : OnnxKernel
{
    /// <inheritdoc />
    internal override string OpType => "Conv";

    /// <inheritdoc />
    internal override int MinInputs => 2;

    /// <inheritdoc />
    internal override int MaxInputs => 3;

    /// <inheritdoc />
    internal override string[] Attributes => new[]
    {
        "auto_pad", "dilations", "group", "kernel_shape", "pads", "strides",
    };

    /// <inheritdoc />
    internal override object Prepare(OnnxNodeLoadContext context) => OnnxConvolution.Prepare(context, false);

    /// <inheritdoc />
    internal override void Run(OnnxOperatorContext context) => OnnxConvolution.Run(context);
}
