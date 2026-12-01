using System;

namespace CodeBrix.Ollama.ModelManager; //was previously: snac/layers.py@8f79a718;

/// <summary>
/// One <c>ResidualUnit</c> of a SNAC model: <c>x + conv1x1(snake(conv7_dilated(snake(x))))</c>.
/// </summary>
/// <remarks>
/// The dilated convolution is padded by <c>3 * dilation</c> at each end, which keeps the length of the time
/// axis exactly as it was, so the publisher's crop of <c>x</c> - taken only when the two lengths differ -
/// never happens for the kernel of seven SNAC builds every unit with. <see cref="SnacDecoderLayout"/> checks
/// that rather than assuming it.
/// </remarks>
internal sealed class SnacResidualUnitLayout
{
    /// <summary>The kernel of the dilated convolution, which every SNAC residual unit is built with.</summary>
    internal const int Kernel = 7;

    /// <summary>
    /// Lays out the unit at <paramref name="module"/>.
    /// </summary>
    /// <param name="module">The module path, for example <c>decoder.model.2.block.3</c>.</param>
    /// <param name="channels">The channels the unit reads and writes.</param>
    /// <param name="dilation">The dilation of its seven-tap convolution.</param>
    /// <param name="groups">The groups of its seven-tap convolution: the channel count when the model is
    /// depthwise, one otherwise.</param>
    internal SnacResidualUnitLayout(string module, int channels, int dilation, int groups)
    {
        if (string.IsNullOrEmpty(module))
        {
            throw new ArgumentException("A module path is required.", nameof(module));
        }

        Module = module;
        Channels = channels;
        Dilation = dilation;
        string block = module + ".block.";
        FirstSnake = new SnacSnakeLayout(block + "0", channels);
        DilatedConv = new SnacConvLayout(block + "1", channels, channels, Kernel, 1, dilation,
            ((Kernel - 1) * dilation) / 2, groups, 0, false, true);
        SecondSnake = new SnacSnakeLayout(block + "2", channels);
        PointwiseConv = new SnacConvLayout(block + "3", channels, channels, 1, 1, 1, 0, 1, 0, false, true);
    }

    /// <summary>The module path.</summary>
    internal string Module { get; }

    /// <summary>The channels the unit reads and writes.</summary>
    internal int Channels { get; }

    /// <summary>The dilation of the seven-tap convolution.</summary>
    internal int Dilation { get; }

    /// <summary>The activation before the dilated convolution.</summary>
    internal SnacSnakeLayout FirstSnake { get; }

    /// <summary>The seven-tap dilated convolution.</summary>
    internal SnacConvLayout DilatedConv { get; }

    /// <summary>The activation between the two convolutions.</summary>
    internal SnacSnakeLayout SecondSnake { get; }

    /// <summary>The one-tap convolution the unit ends with.</summary>
    internal SnacConvLayout PointwiseConv { get; }

    /// <summary>Returns the module path.</summary>
    /// <returns>The value of <see cref="Module"/>.</returns>
    public override string ToString()
    {
        return Module;
    }
}
