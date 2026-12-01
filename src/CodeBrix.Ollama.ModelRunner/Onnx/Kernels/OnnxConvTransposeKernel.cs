namespace CodeBrix.Ollama.ModelRunner;

/// <summary>
/// <c>ConvTranspose</c>: a one-dimensional transposed convolution - strided, dilated, padded, grouped, with
/// output padding - of an [N, C, L] input by a [C, M/group, k] weight, with an optional bias of M.
/// </summary>
/// <remarks>
/// <para>
/// THE WEIGHT IS [C, M/group, k], input channels first, which is the other way round from <c>Conv</c>.
/// Input position i of input channel c adds weight[c, m, k] times its value into output position
/// i * stride + k * dilation - pads[0] of every output channel m of c's group, and every output position
/// starts from its bias. The output is stride * (L - 1) + output_padding + (k - 1) * dilation + 1 - pads[0] -
/// pads[1] positions long, as the specification gives it; output_padding only lengthens the output at its end,
/// and the positions it adds hold whatever taps reach them plus the bias.
/// </para>
/// <para>
/// It is computed GATHERED rather than scattered: as <c>stride</c> independent matrix multiplies, one per
/// remainder of the output position, each of which writes its own positions once - see
/// <see cref="OnnxConvolutionPhase"/>. That is what lets it run on several threads with nothing to add up
/// afterwards, and it never multiplies a tap that cannot reach the position being computed.
/// </para>
/// <para>
/// THE ONE-DIMENSIONAL FORM ONLY, and <c>output_shape</c> and auto_pad SAME_UPPER or SAME_LOWER are refused
/// when the model is loaded; <see cref="OnnxConvolutionSettings"/> says why. So is an output_padding that is
/// not less than either the stride or the dilation, which the specification does not allow.
/// </para>
/// </remarks>
internal sealed class OnnxConvTransposeKernel : OnnxKernel
{
    /// <inheritdoc />
    internal override string OpType => "ConvTranspose";

    /// <inheritdoc />
    internal override int MinInputs => 2;

    /// <inheritdoc />
    internal override int MaxInputs => 3;

    /// <inheritdoc />
    internal override string[] Attributes => new[]
    {
        "auto_pad", "dilations", "group", "kernel_shape", "output_padding", "output_shape", "pads", "strides",
    };

    /// <inheritdoc />
    internal override object Prepare(OnnxNodeLoadContext context) => OnnxConvolution.Prepare(context, true);

    /// <inheritdoc />
    internal override void Run(OnnxOperatorContext context) => OnnxConvolution.Run(context);
}
