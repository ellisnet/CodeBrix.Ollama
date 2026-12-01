using System;
using System.Collections.Generic;

namespace CodeBrix.Ollama.ModelManager; //was previously: snac/layers.py@8f79a718;

/// <summary>
/// One <c>DecoderBlock</c> of a SNAC model: an activation, a transposed convolution that stretches the time
/// axis by the block's stride, a noise block when the model has them, and three residual units dilated by
/// one, three and nine.
/// </summary>
internal sealed class SnacDecoderBlockLayout
{
    /// <summary>The dilations of a block's three residual units, in order.</summary>
    internal static readonly int[] Dilations = { 1, 3, 9 };

    /// <summary>
    /// Lays out the block at <paramref name="module"/>.
    /// </summary>
    /// <param name="module">The module path, for example <c>decoder.model.2</c>.</param>
    /// <param name="index">Which block this is, counting from nought.</param>
    /// <param name="inChannels">The channels the block reads.</param>
    /// <param name="outChannels">The channels the block writes.</param>
    /// <param name="stride">How many times longer the block makes the time axis.</param>
    /// <param name="noise">Whether the block has a noise block.</param>
    /// <param name="depthwise">Whether the residual units' dilated convolutions are depthwise.</param>
    /// <param name="lengthPerLatent">The length the block's transposed convolution writes for one latent frame.</param>
    internal SnacDecoderBlockLayout(string module, int index, int inChannels, int outChannels, int stride,
        bool noise, bool depthwise, long lengthPerLatent)
    {
        if (string.IsNullOrEmpty(module))
        {
            throw new ArgumentException("A module path is required.", nameof(module));
        }

        Module = module;
        Index = index;
        InChannels = inChannels;
        OutChannels = outChannels;
        Stride = stride;
        LengthPerLatent = lengthPerLatent;

        string block = module + ".block.";
        Snake = new SnacSnakeLayout(block + "0", inChannels);
        Upsample = new SnacConvLayout(block + "1", inChannels, outChannels, 2 * stride, stride, 1,
            (stride + 1) / 2, 1, stride % 2, true, true);

        int next = 2;
        if (noise)
        {
            NoiseProjection = new SnacConvLayout(block + "2.linear", outChannels, outChannels, 1, 1, 1, 0, 1, 0,
                false, false);
            next = 3;
        }

        var units = new List<SnacResidualUnitLayout>(Dilations.Length);
        foreach (int dilation in Dilations)
        {
            units.Add(new SnacResidualUnitLayout(block + next, outChannels, dilation, depthwise ? outChannels : 1));
            next++;
        }

        ResidualUnits = units;
    }

    /// <summary>The module path.</summary>
    internal string Module { get; }

    /// <summary>Which block this is, counting from nought; it is also the number of the block's noise input.</summary>
    internal int Index { get; }

    /// <summary>The channels the block reads.</summary>
    internal int InChannels { get; }

    /// <summary>The channels the block writes.</summary>
    internal int OutChannels { get; }

    /// <summary>How many times longer the block makes the time axis.</summary>
    internal int Stride { get; }

    /// <summary>
    /// The length of the time axis right after the transposed convolution, per latent frame. It is the length
    /// of the noise this block's noise input carries, as a multiple of the latent length <c>N</c>.
    /// </summary>
    internal long LengthPerLatent { get; }

    /// <summary>The activation the block starts with.</summary>
    internal SnacSnakeLayout Snake { get; }

    /// <summary>The transposed convolution that stretches the time axis.</summary>
    internal SnacConvLayout Upsample { get; }

    /// <summary>The noise block's bias-free projection, or <see langword="null"/> when the model has no noise.</summary>
    internal SnacConvLayout NoiseProjection { get; }

    /// <summary>The three residual units, dilated by one, three and nine.</summary>
    internal IReadOnlyList<SnacResidualUnitLayout> ResidualUnits { get; }

    /// <summary>The name of the graph input this block's noise arrives through.</summary>
    internal string NoiseInputName => SnacDecoderLayout.NoiseInputPrefix + Index;

    /// <summary>Returns the module path.</summary>
    /// <returns>The value of <see cref="Module"/>.</returns>
    public override string ToString()
    {
        return Module;
    }
}
