using System;
using System.Collections.Generic;

namespace CodeBrix.Ollama.ModelManager; //was previously: snac/layers.py@8f79a718, snac/vq.py@8f79a718;

/// <summary>
/// One convolution of a SNAC model, as the publisher's module tree declares it: where it sits, what it maps
/// from and to, and every argument its <c>nn.Conv1d</c> or <c>nn.ConvTranspose1d</c> was built with.
/// </summary>
/// <remarks>
/// <para>
/// Every convolution in SNAC, the noise block's bias-free projection included, is a <c>WNConv1d</c> or a
/// <c>WNConvTranspose1d</c> - the layer wrapped in weight normalization - so the checkpoint holds each weight
/// as a magnitude and a direction rather than as one tensor. <see cref="WeightShape"/> is the shape of the
/// DIRECTION, which is also the shape of the weight once the two are folded back together.
/// </para>
/// <para>
/// The layout of the weight is the framework's: <c>[out, in / groups, kernel]</c> for a convolution and
/// <c>[in, out / groups, kernel]</c> for a transposed one. ONNX's <c>Conv</c> and <c>ConvTranspose</c> lay
/// their weights out the same way, so a folded weight is written into the graph as it stands.
/// </para>
/// </remarks>
internal sealed class SnacConvLayout
{
    internal SnacConvLayout(string module, int inChannels, int outChannels, int kernel, int stride, int dilation,
        int padding, int groups, int outputPadding, bool isTransposed, bool hasBias)
    {
        if (string.IsNullOrEmpty(module))
        {
            throw new ArgumentException("A module path is required.", nameof(module));
        }

        if (inChannels < 1 || outChannels < 1 || kernel < 1 || stride < 1 || dilation < 1 || padding < 0
            || groups < 1 || outputPadding < 0 || inChannels % groups != 0 || outChannels % groups != 0)
        {
            throw new ArgumentException("The convolution " + module + " is not one a SNAC model can declare.",
                nameof(module));
        }

        Module = module;
        InChannels = inChannels;
        OutChannels = outChannels;
        Kernel = kernel;
        Stride = stride;
        Dilation = dilation;
        Padding = padding;
        Groups = groups;
        OutputPadding = outputPadding;
        IsTransposed = isTransposed;
        HasBias = hasBias;
        WeightShape = isTransposed
            ? new long[] { inChannels, outChannels / groups, kernel }
            : new long[] { outChannels, inChannels / groups, kernel };
    }

    /// <summary>The module path, for example <c>decoder.model.2.block.1</c>.</summary>
    internal string Module { get; }

    /// <summary>The channels the convolution reads.</summary>
    internal int InChannels { get; }

    /// <summary>The channels the convolution writes.</summary>
    internal int OutChannels { get; }

    /// <summary>The kernel length.</summary>
    internal int Kernel { get; }

    /// <summary>The stride.</summary>
    internal int Stride { get; }

    /// <summary>The dilation.</summary>
    internal int Dilation { get; }

    /// <summary>The padding, the same at both ends of the time axis.</summary>
    internal int Padding { get; }

    /// <summary>The number of groups the channels are split into.</summary>
    internal int Groups { get; }

    /// <summary>The extra length a transposed convolution adds at the end; nought for a convolution.</summary>
    internal int OutputPadding { get; }

    /// <summary>Whether this is a <c>ConvTranspose1d</c> rather than a <c>Conv1d</c>.</summary>
    internal bool IsTransposed { get; }

    /// <summary>Whether the layer carries a bias.</summary>
    internal bool HasBias { get; }

    /// <summary>The weight's shape, in the framework's layout - which is ONNX's layout too.</summary>
    internal IReadOnlyList<long> WeightShape { get; }

    /// <summary>The shape of the weight normalization's magnitude: one value per entry of dimension nought.</summary>
    internal IReadOnlyList<long> MagnitudeShape => new long[] { WeightShape[0], 1, 1 };

    /// <summary>The name the folded weight carries in a plain state dictionary.</summary>
    internal string WeightName => Module + ".weight";

    /// <summary>The name of the bias, which a weight-normalized layer keeps as it is.</summary>
    internal string BiasName => Module + ".bias";

    /// <summary>The ONNX operator this layer becomes.</summary>
    internal string OpType => IsTransposed ? "ConvTranspose" : "Conv";

    /// <summary>
    /// The length this layer writes for a given input length, by the framework's own formula - which ONNX's
    /// <c>Conv</c> and <c>ConvTranspose</c> share.
    /// </summary>
    /// <param name="inputLength">The length of the time axis it reads.</param>
    /// <returns>The length of the time axis it writes.</returns>
    internal long OutputLength(long inputLength)
    {
        long span = ((long)Dilation * (Kernel - 1)) + 1;
        return IsTransposed
            ? ((inputLength - 1) * Stride) - (2L * Padding) + span + OutputPadding
            : ((inputLength + (2L * Padding) - span) / Stride) + 1;
    }

    /// <summary>Returns the module path.</summary>
    /// <returns>The value of <see cref="Module"/>.</returns>
    public override string ToString()
    {
        return Module;
    }
}
