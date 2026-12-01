using System;
using System.Collections.Generic;
using System.Globalization;

namespace CodeBrix.Ollama.ModelManager; //was previously: snac/snac.py@8f79a718, snac/layers.py@8f79a718, snac/vq.py@8f79a718;

/// <summary>
/// The whole module tree of a SNAC model, worked out from its configuration exactly as the publisher's
/// constructors build it: every convolution and every activation, where it sits, and what shape each of its
/// parameters has. It is the one description both halves of the export read - the checkpoint reader, which
/// holds every tensor in the file to it, and the graph builder, which walks it to write the decoder.
/// </summary>
/// <remarks>
/// <para>
/// DECODING is <c>SNAC.decode</c>: <c>quantizer.from_codes(codes)</c>, then <c>decoder(z_q)</c>. Each quantizer
/// looks its codes up in its codebook, projects them to the latent width with its <c>out_proj</c> and repeats
/// every frame by its stride; the three results are summed into the latent, whose length <c>N</c> is
/// <c>vq_strides[0]</c> times the coarsest quantizer's. The decoder then stretches <c>N</c> by each block's
/// stride in turn and writes one channel of audio, <c>N * hop_length</c> samples long.
/// </para>
/// <para>
/// THE ENCODER and every quantizer's <c>in_proj</c> are laid out too, though decoding never reads them, so that
/// the checkpoint reader recognises each of their tensors by name and shape and leaves it behind ON PURPOSE.
/// A tensor that is in neither half is refused.
/// </para>
/// </remarks>
internal sealed class SnacDecoderLayout
{
    /// <summary>What every codes input's name starts with; the quantizer's number follows.</summary>
    internal const string CodesInputPrefix = "codes_";

    /// <summary>What every noise input's name starts with; the decoder block's number follows.</summary>
    internal const string NoiseInputPrefix = "noise_";

    /// <summary>The name of the graph's one output.</summary>
    internal const string AudioOutputName = "audio";

    /// <summary>The symbolic dimension every length in the graph is a multiple of: the coarsest codes' length.</summary>
    internal const string CoarsestLengthName = "T0";

    /// <summary>The kernel of the decoder's first convolution and of its last one.</summary>
    internal const int EdgeKernel = 7;

    internal SnacDecoderLayout(SnacDecoderConfig config)
    {
        Config = config ?? throw new ArgumentNullException(nameof(config));
        LatentPerCoarsest = config.VqStrides[0];

        var quantizers = new List<SnacQuantizerLayout>(config.VqStrides.Count);
        for (int i = 0; i < config.VqStrides.Count; i++)
        {
            int stride = config.VqStrides[i];
            quantizers.Add(new SnacQuantizerLayout(i, stride, config.CodebookSize, config.CodebookDim,
                config.LatentDim, LatentPerCoarsest / stride));
        }

        Quantizers = quantizers;

        int latent = config.LatentDim;
        int channels = config.DecoderDim;
        int next;
        if (config.Depthwise)
        {
            InputDepthwiseConv = new SnacConvLayout("decoder.model.0", latent, latent, EdgeKernel, 1, 1,
                EdgeKernel / 2, latent, 0, false, true);
            InputConv = new SnacConvLayout("decoder.model.1", latent, channels, 1, 1, 1, 0, 1, 0, false, true);
            next = 2;
        }
        else
        {
            InputConv = new SnacConvLayout("decoder.model.0", latent, channels, EdgeKernel, 1, 1, EdgeKernel / 2,
                1, 0, false, true);
            next = 1;
        }

        var blocks = new List<SnacDecoderBlockLayout>(config.DecoderRates.Count);
        long length = 1;
        int output = channels;
        for (int i = 0; i < config.DecoderRates.Count; i++)
        {
            int stride = config.DecoderRates[i];
            int input = channels >> i;
            output = channels >> (i + 1);
            length *= stride;
            blocks.Add(new SnacDecoderBlockLayout("decoder.model." + (next + i).ToString(CultureInfo.InvariantCulture),
                i, input, output, stride, config.Noise, config.Depthwise, length));
        }

        Blocks = blocks;
        next += blocks.Count;
        FinalSnake = new SnacSnakeLayout("decoder.model." + next.ToString(CultureInfo.InvariantCulture), output);
        FinalConv = new SnacConvLayout("decoder.model." + (next + 1).ToString(CultureInfo.InvariantCulture), output, 1,
            EdgeKernel, 1, 1, EdgeKernel / 2, 1, 0, false, true);
        TanhModule = "decoder.model." + (next + 2).ToString(CultureInfo.InvariantCulture);
        AudioPerLatent = length;

        LayOutEncoder(config, out List<SnacConvLayout> encoderConvs, out List<SnacSnakeLayout> encoderSnakes);
        EncoderConvs = encoderConvs;
        EncoderSnakes = encoderSnakes;

        RequireLengths();
    }

    /// <summary>The configuration the layout was worked out from.</summary>
    internal SnacDecoderConfig Config { get; }

    /// <summary>The quantizers, coarsest first.</summary>
    internal IReadOnlyList<SnacQuantizerLayout> Quantizers { get; }

    /// <summary>The decoder's depthwise seven-tap convolution, or <see langword="null"/> when the model is not depthwise.</summary>
    internal SnacConvLayout InputDepthwiseConv { get; }

    /// <summary>
    /// The convolution that takes the latent to the decoder's width: one tap after the depthwise convolution,
    /// seven taps on its own when the model is not depthwise.
    /// </summary>
    internal SnacConvLayout InputConv { get; }

    /// <summary>The decoder blocks, in order.</summary>
    internal IReadOnlyList<SnacDecoderBlockLayout> Blocks { get; }

    /// <summary>The activation after the last block.</summary>
    internal SnacSnakeLayout FinalSnake { get; }

    /// <summary>The seven-tap convolution that writes the one channel of audio, before the <c>tanh</c>.</summary>
    internal SnacConvLayout FinalConv { get; }

    /// <summary>The module path of the <c>nn.Tanh</c> the decoder ends with, which has no parameters.</summary>
    internal string TanhModule { get; }

    /// <summary>The encoder's convolutions, which decoding leaves behind.</summary>
    internal IReadOnlyList<SnacConvLayout> EncoderConvs { get; }

    /// <summary>The encoder's activations, which decoding leaves behind.</summary>
    internal IReadOnlyList<SnacSnakeLayout> EncoderSnakes { get; }

    /// <summary>The latent length <c>N</c> per code of the coarsest quantizer: <c>vq_strides[0]</c>.</summary>
    internal int LatentPerCoarsest { get; }

    /// <summary>The samples of audio the decoder writes per latent frame: the product of the decoder's rates.</summary>
    internal long AudioPerLatent { get; }

    /// <summary>Every convolution decoding reads, in the order the graph runs them.</summary>
    internal IReadOnlyList<SnacConvLayout> DecodeConvs
    {
        get
        {
            var convs = new List<SnacConvLayout>();
            foreach (SnacQuantizerLayout quantizer in Quantizers)
            {
                convs.Add(quantizer.OutProjection);
            }

            if (InputDepthwiseConv != null)
            {
                convs.Add(InputDepthwiseConv);
            }

            convs.Add(InputConv);
            foreach (SnacDecoderBlockLayout block in Blocks)
            {
                convs.Add(block.Upsample);
                if (block.NoiseProjection != null)
                {
                    convs.Add(block.NoiseProjection);
                }

                foreach (SnacResidualUnitLayout unit in block.ResidualUnits)
                {
                    convs.Add(unit.DilatedConv);
                    convs.Add(unit.PointwiseConv);
                }
            }

            convs.Add(FinalConv);
            return convs;
        }
    }

    /// <summary>Every activation decoding runs, in the order the graph runs them.</summary>
    internal IReadOnlyList<SnacSnakeLayout> DecodeSnakes
    {
        get
        {
            var snakes = new List<SnacSnakeLayout>();
            foreach (SnacDecoderBlockLayout block in Blocks)
            {
                snakes.Add(block.Snake);
                foreach (SnacResidualUnitLayout unit in block.ResidualUnits)
                {
                    snakes.Add(unit.FirstSnake);
                    snakes.Add(unit.SecondSnake);
                }
            }

            snakes.Add(FinalSnake);
            return snakes;
        }
    }

    /// <summary>Every convolution the checkpoint holds that decoding leaves behind: the encoder's, then each <c>in_proj</c>.</summary>
    internal IReadOnlyList<SnacConvLayout> SkippedConvs
    {
        get
        {
            var convs = new List<SnacConvLayout>(EncoderConvs);
            foreach (SnacQuantizerLayout quantizer in Quantizers)
            {
                convs.Add(quantizer.InProjection);
            }

            return convs;
        }
    }

    /// <summary>
    /// The length of the time axis, as a multiple of the coarsest codes' length <c>T0</c>, the way the graph's
    /// symbolic dimensions spell it: <c>T0</c> itself, or for instance <c>4*T0</c>.
    /// </summary>
    /// <param name="multiple">How many times <c>T0</c> the length is.</param>
    /// <returns>The dimension's name.</returns>
    internal static string LengthName(long multiple)
    {
        return multiple == 1
            ? CoarsestLengthName
            : multiple.ToString(CultureInfo.InvariantCulture) + "*" + CoarsestLengthName;
    }

    private static void LayOutEncoder(SnacDecoderConfig config, out List<SnacConvLayout> convs,
        out List<SnacSnakeLayout> snakes)
    {
        convs = new List<SnacConvLayout>();
        snakes = new List<SnacSnakeLayout>();
        int width = config.EncoderDim;
        convs.Add(new SnacConvLayout("encoder.block.0", 1, width, EdgeKernel, 1, 1, EdgeKernel / 2, 1, 0, false, true));

        for (int i = 0; i < config.EncoderRates.Count; i++)
        {
            int stride = config.EncoderRates[i];
            int input = width;
            width *= 2;
            string block = "encoder.block." + (i + 1).ToString(CultureInfo.InvariantCulture) + ".block.";
            for (int u = 0; u < SnacDecoderBlockLayout.Dilations.Length; u++)
            {
                var unit = new SnacResidualUnitLayout(block + u.ToString(CultureInfo.InvariantCulture), input,
                    SnacDecoderBlockLayout.Dilations[u], config.Depthwise ? input : 1);
                snakes.Add(unit.FirstSnake);
                convs.Add(unit.DilatedConv);
                snakes.Add(unit.SecondSnake);
                convs.Add(unit.PointwiseConv);
            }

            snakes.Add(new SnacSnakeLayout(block + "3", input));
            convs.Add(new SnacConvLayout(block + "4", input, width, 2 * stride, stride, 1, (stride + 1) / 2, 1, 0,
                false, true));
        }

        string last = "encoder.block." + (config.EncoderRates.Count + 1).ToString(CultureInfo.InvariantCulture);
        convs.Add(new SnacConvLayout(last, width, width, EdgeKernel, 1, 1, EdgeKernel / 2,
            config.Depthwise ? width : 1, 0, false, true));
    }

    /// <summary>
    /// Checks what the graph relies on rather than assuming it: that every residual unit's convolution keeps the
    /// length of the time axis, so the publisher's crop of the shortcut never happens, and that each block's
    /// transposed convolution stretches the length by exactly its stride.
    /// </summary>
    private void RequireLengths()
    {
        foreach (SnacDecoderBlockLayout block in Blocks)
        {
            for (long length = 1; length <= 3; length++)
            {
                if (block.Upsample.OutputLength(length) != length * block.Stride)
                {
                    throw new InvalidOperationException("The transposed convolution " + block.Upsample.Module +
                        " does not stretch the time axis by exactly its stride.");
                }

                foreach (SnacResidualUnitLayout unit in block.ResidualUnits)
                {
                    if (unit.DilatedConv.OutputLength(length) != length
                        || unit.PointwiseConv.OutputLength(length) != length)
                    {
                        throw new InvalidOperationException("The residual unit " + unit.Module +
                            " changes the length of the time axis, which the exported graph does not crop for.");
                    }
                }
            }
        }

        if (InputConv.OutputLength(5) != 5 || FinalConv.OutputLength(5) != 5
            || (InputDepthwiseConv != null && InputDepthwiseConv.OutputLength(5) != 5))
        {
            throw new InvalidOperationException(
                "The decoder's first or last convolution changes the length of the time axis.");
        }
    }
}
