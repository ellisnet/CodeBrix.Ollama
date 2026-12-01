using System;
using System.Collections.Generic;

namespace CodeBrix.Ollama.ModelManager; //was previously: snac/vq.py@8f79a718;

/// <summary>
/// One <c>VectorQuantize</c> of a SNAC model's residual quantizer, as decoding uses it: a codebook looked up
/// by code, a one-tap projection from the codebook's width to the latent width, and a repeat of every frame
/// <see cref="Stride"/> times along the time axis.
/// </summary>
/// <remarks>
/// The quantizer's <c>in_proj</c> is what ENCODING projects the latent down with. Decoding never reads it, so
/// the checkpoint's copy is checked and left behind.
/// </remarks>
internal sealed class SnacQuantizerLayout
{
    internal SnacQuantizerLayout(int index, int stride, int codebookSize, int codebookDim, int latentDim,
        int lengthPerCoarsest)
    {
        if (stride < 1 || codebookSize < 1 || codebookDim < 1 || lengthPerCoarsest < 1)
        {
            throw new ArgumentException("Quantizer " + index + " is not one a SNAC model can declare.",
                nameof(stride));
        }

        Index = index;
        Stride = stride;
        CodebookSize = codebookSize;
        CodebookDim = codebookDim;
        LengthPerCoarsest = lengthPerCoarsest;
        Module = "quantizer.quantizers." + index;
        OutProjection = new SnacConvLayout(Module + ".out_proj", codebookDim, latentDim, 1, 1, 1, 0, 1, 0, false,
            true);
        InProjection = new SnacConvLayout(Module + ".in_proj", latentDim, codebookDim, 1, 1, 1, 0, 1, 0, false,
            true);
    }

    /// <summary>Which quantizer this is, counting from nought; it is also the number of its codes input.</summary>
    internal int Index { get; }

    /// <summary>How many latent frames one code covers.</summary>
    internal int Stride { get; }

    /// <summary>The number of entries in the codebook.</summary>
    internal int CodebookSize { get; }

    /// <summary>The width of one codebook entry.</summary>
    internal int CodebookDim { get; }

    /// <summary>
    /// How many codes this quantizer has for each code of the coarsest one: its codes input is this many
    /// times as long as <c>codes_0</c>.
    /// </summary>
    internal int LengthPerCoarsest { get; }

    /// <summary>The module path, for example <c>quantizer.quantizers.0</c>.</summary>
    internal string Module { get; }

    /// <summary>The name of the codebook, an <c>nn.Embedding</c> weight.</summary>
    internal string CodebookName => Module + ".codebook.weight";

    /// <summary>The shape of the codebook: <c>[codebook size, codebook width]</c>.</summary>
    internal IReadOnlyList<long> CodebookShape => new long[] { CodebookSize, CodebookDim };

    /// <summary>The projection decoding reads, from the codebook's width to the latent width.</summary>
    internal SnacConvLayout OutProjection { get; }

    /// <summary>The projection encoding reads, which decoding leaves behind.</summary>
    internal SnacConvLayout InProjection { get; }

    /// <summary>The name of the graph input this quantizer's codes arrive through.</summary>
    internal string CodesInputName => SnacDecoderLayout.CodesInputPrefix + Index;

    /// <summary>Returns the module path.</summary>
    /// <returns>The value of <see cref="Module"/>.</returns>
    public override string ToString()
    {
        return Module;
    }
}
