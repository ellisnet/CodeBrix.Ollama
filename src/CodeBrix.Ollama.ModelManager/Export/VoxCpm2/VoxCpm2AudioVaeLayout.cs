using System;
using System.Collections.Generic;
using System.Globalization;

namespace CodeBrix.Ollama.ModelManager; //was previously: src/voxcpm/modules/audiovae/audio_vae_v2.py@300e4260;

/// <summary>
/// One weight-normalized causal convolution of the VoxCPM2 audio VAE - <c>WNCausalConv1d</c> or
/// <c>WNCausalTransposeConv1d</c> - with the padding its wrapper applies made explicit.
/// </summary>
/// <remarks>
/// <para>
/// THE PADDING IS ONE-SIDED. <c>CausalConv1d</c> pads <c>2 * padding - output_padding</c> zeros on the LEFT and none
/// on the right, and hands <c>nn.Conv1d</c> no padding of its own; for a kernel of seven with <c>padding=3d</c>
/// that is <c>6d</c> = <c>(kernel - 1) * dilation</c>, so the output is as long as the input and each output sees
/// only the present and the past. <c>CausalTransposeConv1d</c> runs <c>nn.ConvTranspose1d</c> with no padding and
/// then DROPS the last <c>2 * padding - output_padding</c> outputs; for a kernel of <c>2s</c>, <c>padding =
/// ceil(s / 2)</c> and <c>output_padding = s % 2</c> that is exactly <c>s</c>, and the output is <c>s</c> times as
/// long as the input. In ONNX the first is <c>Conv</c> with <c>pads = [left, 0]</c> and the second
/// <c>ConvTranspose</c> with <c>pads = [0, trim]</c>, which crops the end the same way.
/// </para>
/// <para>
/// The weight is folded out of <c>weight_g</c> and <c>weight_v</c> with the norm taken over every dimension but the
/// first: per output channel for a convolution (<c>[out, in / groups, k]</c>), per INPUT channel for a transposed
/// one (<c>[in, out / groups, k]</c>), as <c>torch.nn.utils.weight_norm</c>'s default <c>dim=0</c> takes it.
/// </para>
/// </remarks>
internal sealed class VoxCpm2ConvLayout
{
    internal VoxCpm2ConvLayout(string module, int inChannels, int outChannels, int kernel, int stride, int dilation,
        int groups, int padding, int outputPadding, bool isTransposed, bool hasBias = true)
    {
        if (string.IsNullOrEmpty(module))
        {
            throw new ArgumentException("A module path is required.", nameof(module));
        }

        if (inChannels < 1 || outChannels < 1 || kernel < 1 || stride < 1 || dilation < 1 || groups < 1
            || padding < 0 || outputPadding < 0 || inChannels % groups != 0 || outChannels % groups != 0
            || 2 * padding < outputPadding)
        {
            throw new ArgumentException("The convolution " + module + " is not one the audio VAE can declare.",
                nameof(module));
        }

        Module = module;
        InChannels = inChannels;
        OutChannels = outChannels;
        Kernel = kernel;
        Stride = stride;
        Dilation = dilation;
        Groups = groups;
        Padding = padding;
        OutputPadding = outputPadding;
        IsTransposed = isTransposed;
        HasBias = hasBias;
        WeightShape = isTransposed
            ? new long[] { inChannels, outChannels / groups, kernel }
            : new long[] { outChannels, inChannels / groups, kernel };
    }

    /// <summary>The module path, for example <c>decoder.model.2.block.1</c>.</summary>
    internal string Module { get; }

    internal int InChannels { get; }

    internal int OutChannels { get; }

    internal int Kernel { get; }

    internal int Stride { get; }

    internal int Dilation { get; }

    internal int Groups { get; }

    /// <summary>The <c>padding</c> argument the causal wrapper was given, which it does not pass on.</summary>
    internal int Padding { get; }

    /// <summary>The <c>output_padding</c> argument the causal wrapper was given, which it does not pass on.</summary>
    internal int OutputPadding { get; }

    internal bool IsTransposed { get; }

    internal bool HasBias { get; }

    /// <summary>
    /// How many samples the causal wrapper adds on the left (a convolution) or drops from the end (a transposed
    /// one): <c>2 * padding - output_padding</c>.
    /// </summary>
    internal int CausalPadding => (2 * Padding) - OutputPadding;

    /// <summary>The ONNX <c>pads</c> attribute: <c>[left, 0]</c> for a convolution, <c>[0, trim]</c> for a transposed one.</summary>
    internal long[] Pads => IsTransposed ? new long[] { 0, CausalPadding } : new long[] { CausalPadding, 0 };

    /// <summary>The folded weight's shape.</summary>
    internal IReadOnlyList<long> WeightShape { get; }

    /// <summary>The magnitude's shape: one value per entry of the weight's first dimension.</summary>
    internal IReadOnlyList<long> MagnitudeShape => new long[] { WeightShape[0], 1, 1 };

    internal string WeightName => Module + ".weight";

    internal string BiasName => Module + ".bias";

    internal string OpType => IsTransposed ? "ConvTranspose" : "Conv";

    /// <summary>
    /// The length of the output for an input of <paramref name="inputLength"/> samples.
    /// </summary>
    internal long OutputLength(long inputLength)
    {
        long span = ((long)Dilation * (Kernel - 1)) + 1;
        return IsTransposed
            ? ((inputLength - 1) * Stride) + span - CausalPadding
            : ((inputLength + CausalPadding - span) / Stride) + 1;
    }

    public override string ToString() => Module;
}

/// <summary>A <c>Snake1d</c> activation: its <c>alpha</c>, <c>[1, channels, 1]</c>.</summary>
internal sealed class VoxCpm2SnakeLayout
{
    internal VoxCpm2SnakeLayout(string module, int channels)
    {
        Module = module;
        Channels = channels;
    }

    internal string Module { get; }

    internal int Channels { get; }

    internal string AlphaName => Module + ".alpha";

    internal string ReciprocalName => Module + ".alpha_reciprocal";

    internal IReadOnlyList<long> AlphaShape => new long[] { 1, Channels, 1 };
}

/// <summary>
/// <c>CausalResidualUnit</c>: <c>x + conv1x1(snake(dwconv_k7_dilated(snake(x))))</c>.
/// </summary>
internal sealed class VoxCpm2ResidualUnitLayout
{
    internal VoxCpm2ResidualUnitLayout(string module, int channels, int dilation, int groups)
    {
        Module = module;
        FirstSnake = new VoxCpm2SnakeLayout(module + ".block.0", channels);
        DilatedConv = new VoxCpm2ConvLayout(module + ".block.1", channels, channels, 7, 1, dilation, groups,
            (6 * dilation) / 2, 0, false);
        SecondSnake = new VoxCpm2SnakeLayout(module + ".block.2", channels);
        PointwiseConv = new VoxCpm2ConvLayout(module + ".block.3", channels, channels, 1, 1, 1, 1, 0, 0, false);
    }

    internal string Module { get; }

    internal VoxCpm2SnakeLayout FirstSnake { get; }

    internal VoxCpm2ConvLayout DilatedConv { get; }

    internal VoxCpm2SnakeLayout SecondSnake { get; }

    internal VoxCpm2ConvLayout PointwiseConv { get; }
}

/// <summary>
/// <c>CausalDecoderBlock</c> and the sample-rate conditioning in front of it: the affine on its input, a snake, the
/// upsampling transposed convolution and three residual units at dilations 1, 3 and 9.
/// </summary>
internal sealed class VoxCpm2DecoderBlockLayout
{
    internal VoxCpm2DecoderBlockLayout(int index, int inChannels, int outChannels, int stride, bool depthwise,
        bool conditioned)
    {
        Index = index;
        Module = "decoder.model." + index.ToString(CultureInfo.InvariantCulture);
        InChannels = inChannels;
        OutChannels = outChannels;
        Stride = stride;
        ConditionModule = conditioned ? "decoder.sr_cond_model." + index.ToString(CultureInfo.InvariantCulture) : null;
        Snake = new VoxCpm2SnakeLayout(Module + ".block.0", inChannels);
        Upsample = new VoxCpm2ConvLayout(Module + ".block.1", inChannels, outChannels, 2 * stride, stride, 1, 1,
            (stride + 1) / 2, stride % 2, true);
        int groups = depthwise ? outChannels : 1;
        ResidualUnits = new[]
        {
            new VoxCpm2ResidualUnitLayout(Module + ".block.2", outChannels, 1, groups),
            new VoxCpm2ResidualUnitLayout(Module + ".block.3", outChannels, 3, groups),
            new VoxCpm2ResidualUnitLayout(Module + ".block.4", outChannels, 9, groups)
        };
    }

    /// <summary>The block's index in <c>decoder.model</c>.</summary>
    internal int Index { get; }

    internal string Module { get; }

    internal int InChannels { get; }

    internal int OutChannels { get; }

    internal int Stride { get; }

    /// <summary>The conditioning layer in front of the block, or <see langword="null"/> when the decoder has none.</summary>
    internal string ConditionModule { get; }

    /// <summary>The conditioning scale table, <c>[buckets, in]</c>.</summary>
    internal string ScaleTableName => ConditionModule + ".scale_embed.weight";

    /// <summary>The conditioning bias table, <c>[buckets, in]</c>.</summary>
    internal string BiasTableName => ConditionModule + ".bias_embed.weight";

    internal VoxCpm2SnakeLayout Snake { get; }

    internal VoxCpm2ConvLayout Upsample { get; }

    internal IReadOnlyList<VoxCpm2ResidualUnitLayout> ResidualUnits { get; }
}

/// <summary>
/// The VoxCPM2 audio VAE as <c>audiovae.pth</c> holds it: the decoder this route exports, layer by layer, and the
/// encoder it leaves behind, whose tensors are still held to their names and shapes so that they are recognised
/// rather than ignored.
/// </summary>
/// <remarks>
/// <para>
/// THE DECODER (<c>CausalDecoder</c> with sample-rate conditioning, so <c>decoder.model</c> is a ModuleList run
/// beside <c>decoder.sr_cond_model</c>): a depthwise seven-tap causal convolution at the latent width and a
/// one-tap convolution up to <c>decoder_dim</c> (one seven-tap convolution when not depthwise); one decoder block
/// per stride, each halving the width; a snake; a seven-tap causal convolution down to one channel; and a
/// <c>tanh</c>. In front of every decoder block the conditioning layer multiplies each channel by
/// <c>scale_embed[bucket]</c> and adds <c>bias_embed[bucket]</c>, where the bucket is the output sample rate's.
/// </para>
/// </remarks>
internal sealed class VoxCpm2AudioVaeLayout
{
    /// <summary>The bucket boundaries buffer the decoder carries.</summary>
    internal const string BoundariesName = "decoder.sr_bin_boundaries";

    internal VoxCpm2AudioVaeLayout(VoxCpm2AudioVaeConfig config)
    {
        Config = config ?? throw new ArgumentNullException(nameof(config));
        bool conditioned = config.SrBinBoundaries != null;
        int latent = config.LatentDim;
        int channels = config.DecoderDim;
        int next;
        if (config.Depthwise)
        {
            InputDepthwiseConv = new VoxCpm2ConvLayout("decoder.model.0", latent, latent, 7, 1, 1, latent, 3, 0, false);
            InputConv = new VoxCpm2ConvLayout("decoder.model.1", latent, channels, 1, 1, 1, 1, 0, 0, false);
            next = 2;
        }
        else
        {
            InputConv = new VoxCpm2ConvLayout("decoder.model.0", latent, channels, 7, 1, 1, 1, 3, 0, false);
            next = 1;
        }

        var blocks = new List<VoxCpm2DecoderBlockLayout>(config.DecoderRates.Count);
        int output = channels;
        for (int i = 0; i < config.DecoderRates.Count; i++)
        {
            int input = channels >> i;
            output = channels >> (i + 1);
            blocks.Add(new VoxCpm2DecoderBlockLayout(next + i, input, output, config.DecoderRates[i], config.Depthwise,
                conditioned));
        }

        Blocks = blocks;
        next += blocks.Count;
        FinalSnake = new VoxCpm2SnakeLayout("decoder.model." + next.ToString(CultureInfo.InvariantCulture), output);
        FinalConv = new VoxCpm2ConvLayout("decoder.model." + (next + 1).ToString(CultureInfo.InvariantCulture), output, 1,
            7, 1, 1, 1, 3, 0, false);
        TanhModule = "decoder.model." + (next + 2).ToString(CultureInfo.InvariantCulture);
        LayOutEncoder(config);
    }

    internal VoxCpm2AudioVaeConfig Config { get; }

    /// <summary>The depthwise input convolution, or <see langword="null"/> when the decoder is not depthwise.</summary>
    internal VoxCpm2ConvLayout InputDepthwiseConv { get; }

    internal VoxCpm2ConvLayout InputConv { get; }

    internal IReadOnlyList<VoxCpm2DecoderBlockLayout> Blocks { get; }

    internal VoxCpm2SnakeLayout FinalSnake { get; }

    internal VoxCpm2ConvLayout FinalConv { get; }

    /// <summary>The module index of the closing <c>tanh</c>, which has no parameters.</summary>
    internal string TanhModule { get; }

    /// <summary>How many output samples one latent frame becomes.</summary>
    internal int SamplesPerFrame => Config.DecodeChunkSize;

    /// <summary>The number of conditioning buckets: one more than the boundaries.</summary>
    internal int Buckets => Config.SrBinBoundaries == null ? 0 : Config.SrBinBoundaries.Count + 1;

    /// <summary>The encoder's convolutions, which decoding leaves behind.</summary>
    internal IReadOnlyList<VoxCpm2ConvLayout> EncoderConvs { get; private set; }

    /// <summary>The encoder's snakes, which decoding leaves behind.</summary>
    internal IReadOnlyList<VoxCpm2SnakeLayout> EncoderSnakes { get; private set; }

    /// <summary>Every convolution the decoder runs, in the order it runs them.</summary>
    internal IReadOnlyList<VoxCpm2ConvLayout> DecodeConvs
    {
        get
        {
            var convs = new List<VoxCpm2ConvLayout>();
            if (InputDepthwiseConv != null)
            {
                convs.Add(InputDepthwiseConv);
            }

            convs.Add(InputConv);
            foreach (VoxCpm2DecoderBlockLayout block in Blocks)
            {
                convs.Add(block.Upsample);
                foreach (VoxCpm2ResidualUnitLayout unit in block.ResidualUnits)
                {
                    convs.Add(unit.DilatedConv);
                    convs.Add(unit.PointwiseConv);
                }
            }

            convs.Add(FinalConv);
            return convs;
        }
    }

    /// <summary>Every snake the decoder runs, in the order it runs them.</summary>
    internal IReadOnlyList<VoxCpm2SnakeLayout> DecodeSnakes
    {
        get
        {
            var snakes = new List<VoxCpm2SnakeLayout>();
            foreach (VoxCpm2DecoderBlockLayout block in Blocks)
            {
                snakes.Add(block.Snake);
                foreach (VoxCpm2ResidualUnitLayout unit in block.ResidualUnits)
                {
                    snakes.Add(unit.FirstSnake);
                    snakes.Add(unit.SecondSnake);
                }
            }

            snakes.Add(FinalSnake);
            return snakes;
        }
    }

    /// <summary>
    /// How many latent frames of left context a chunk needs for its later output to equal a whole decode: the
    /// decoder's receptive field into the past, worked back from the last layer to the first.
    /// </summary>
    internal int LeftContextFrames
    {
        get
        {
            //Work backwards: samples of history needed at each rate, converted to the rate below through each
            //transposed convolution, whose output at m reads inputs ceil((m - k + 1) / s) .. floor(m / s) - the
            //crop is at the END, so it shortens nothing on this side.
            long needed = FinalConv.CausalPadding;
            for (int i = Blocks.Count - 1; i >= 0; i--)
            {
                VoxCpm2DecoderBlockLayout block = Blocks[i];
                foreach (VoxCpm2ResidualUnitLayout unit in block.ResidualUnits)
                {
                    needed += unit.DilatedConv.CausalPadding;
                }

                long reach = needed + block.Upsample.Kernel - 1;
                needed = (reach + block.Stride - 1) / block.Stride;
            }

            if (InputDepthwiseConv != null)
            {
                needed += InputDepthwiseConv.CausalPadding;
            }

            return checked((int)(needed + InputConv.CausalPadding));
        }
    }

    private void LayOutEncoder(VoxCpm2AudioVaeConfig config)
    {
        var convs = new List<VoxCpm2ConvLayout>();
        var snakes = new List<VoxCpm2SnakeLayout>();
        int width = config.EncoderDim;
        convs.Add(new VoxCpm2ConvLayout("encoder.block.0", 1, width, 7, 1, 1, 1, 3, 0, false));
        for (int i = 0; i < config.EncoderRates.Count; i++)
        {
            int stride = config.EncoderRates[i];
            int input = width;
            width *= 2;
            int groups = config.Depthwise ? input : 1;
            string module = "encoder.block." + (i + 1).ToString(CultureInfo.InvariantCulture);
            int[] dilations = { 1, 3, 9 };
            for (int u = 0; u < 3; u++)
            {
                var unit = new VoxCpm2ResidualUnitLayout(module + ".block." + u.ToString(CultureInfo.InvariantCulture),
                    input, dilations[u], groups);
                snakes.Add(unit.FirstSnake);
                convs.Add(unit.DilatedConv);
                snakes.Add(unit.SecondSnake);
                convs.Add(unit.PointwiseConv);
            }

            snakes.Add(new VoxCpm2SnakeLayout(module + ".block.3", input));
            convs.Add(new VoxCpm2ConvLayout(module + ".block.4", input, width, 2 * stride, stride, 1, 1,
                (stride + 1) / 2, stride % 2, false));
        }

        convs.Add(new VoxCpm2ConvLayout("encoder.fc_mu", width, config.LatentDim, 3, 1, 1, 1, 1, 0, false));
        convs.Add(new VoxCpm2ConvLayout("encoder.fc_logvar", width, config.LatentDim, 3, 1, 1, 1, 1, 0, false));
        EncoderConvs = convs;
        EncoderSnakes = snakes;
    }
}
