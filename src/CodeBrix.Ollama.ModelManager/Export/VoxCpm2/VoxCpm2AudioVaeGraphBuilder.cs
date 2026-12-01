using System;
using System.Collections.Generic;
using System.Globalization;
using System.Threading;
using System.Threading.Tasks;
using CodeBrix.Ollama.Core;

namespace CodeBrix.Ollama.ModelManager; //was previously: src/voxcpm/modules/audiovae/audio_vae_v2.py@300e4260;

/// <summary>
/// Writes the VoxCPM2 audio VAE's DECODER - latents <c>[B, latent, T]</c> in, a waveform <c>[B, 1, hop * T]</c> out
/// at the output sample rate - as <c>AudioVAE.decode</c> runs it with its default conditioning, the output sample
/// rate's bucket.
/// </summary>
/// <remarks>
/// <para>
/// THE GRAPH IS <c>CausalDecoder.forward</c>, node for node: for every layer of <c>decoder.model</c>, the
/// conditioning affine first when the layer is a decoder block (<c>x * scale_embed[bucket] + bias_embed[bucket]</c>,
/// one scale and one bias per input channel, the bucket being <c>torch.bucketize(out_sample_rate, boundaries)</c>,
/// worked out here from the boundaries the checkpoint carries and stored as the two rows it selects), then the
/// layer. Every convolution states its kernel, stride, dilation, group and one-sided padding as explicit
/// attributes (see <see cref="VoxCpm2ConvLayout"/>); the transposed ones state an output padding of nought.
/// <c>Snake1d</c> is <c>x + r * sin(alpha * x)^2</c> with <c>r = 1 / (alpha + 1e-9)</c> worked out here in single
/// precision, as the publisher's code works it out; the square is the sine times itself. The decoder ends in
/// <c>Tanh</c>. Every weight is single precision; every weight-normalized layer is folded.
/// </para>
/// <para>
/// IT IS CAUSAL: an output sample depends only on latents at or before its own frame, and on
/// <see cref="VoxCpm2AudioVaeLayout.LeftContextFrames"/> frames of history at most, so a runner may decode in
/// chunks - each with that many frames of the previous chunk in front of it, whose output it then drops - and
/// get the same samples as one whole decode.
/// </para>
/// </remarks>
internal sealed class VoxCpm2AudioVaeGraphBuilder
{
    private readonly VoxCpm2AudioVaeLayout _layout;
    private readonly IVoxCpm2Weights _weights;
    private VoxCpm2GraphWriter _writer;
    private int _bucket;

    internal VoxCpm2AudioVaeGraphBuilder(VoxCpm2AudioVaeLayout layout, IVoxCpm2Weights weights)
    {
        _layout = layout ?? throw new ArgumentNullException(nameof(layout));
        _weights = weights ?? throw new ArgumentNullException(nameof(weights));
    }

    /// <summary>The conditioning bucket the graph was built for, or -1 when the decoder is not conditioned.</summary>
    internal int Bucket => _bucket;

    /// <summary>
    /// Writes the decoder graph.
    /// </summary>
    /// <param name="writer">Where the graph goes.</param>
    /// <param name="cancellationToken">A token that cancels the work.</param>
    /// <returns>A task that completes when every node and weight is written.</returns>
    /// <exception cref="CheckpointFormatException">The checkpoint's boundaries are not the configuration's.</exception>
    internal async Task BuildAsync(VoxCpm2GraphWriter writer, CancellationToken cancellationToken)
    {
        _writer = writer ?? throw new ArgumentNullException(nameof(writer));
        _bucket = await BucketAsync(cancellationToken).ConfigureAwait(false);

        string x = writer.Input(VoxCpm2GraphNames.Latents, OnnxTensorDataType.Float, VoxCpm2GraphNames.Batch,
            (long)_layout.Config.LatentDim, VoxCpm2GraphNames.LatentFrames);
        if (_layout.InputDepthwiseConv != null)
        {
            x = await ConvAsync(_layout.InputDepthwiseConv, x, cancellationToken).ConfigureAwait(false);
        }

        x = await ConvAsync(_layout.InputConv, x, cancellationToken).ConfigureAwait(false);
        foreach (VoxCpm2DecoderBlockLayout block in _layout.Blocks)
        {
            if (block.ConditionModule != null)
            {
                x = await ConditionAsync(block, x, cancellationToken).ConfigureAwait(false);
            }

            x = await SnakeAsync(block.Snake, x, cancellationToken).ConfigureAwait(false);
            x = await ConvAsync(block.Upsample, x, cancellationToken).ConfigureAwait(false);
            foreach (VoxCpm2ResidualUnitLayout unit in block.ResidualUnits)
            {
                x = await ResidualAsync(unit, x, cancellationToken).ConfigureAwait(false);
            }
        }

        x = await SnakeAsync(_layout.FinalSnake, x, cancellationToken).ConfigureAwait(false);
        x = await ConvAsync(_layout.FinalConv, x, cancellationToken).ConfigureAwait(false);
        writer.NodeTo("Tanh", _layout.TanhModule + ".Tanh", new[] { x }, VoxCpm2GraphNames.Audio);
        writer.Output(VoxCpm2GraphNames.Audio, OnnxTensorDataType.Float, VoxCpm2GraphNames.Batch, 1L,
            VoxCpm2GraphNames.AudioSamples(_layout.SamplesPerFrame));
    }

    /// <summary>
    /// Reads the boundaries the checkpoint carries, holds them to the configuration's, and works out the bucket.
    /// </summary>
    private async Task<int> BucketAsync(CancellationToken cancellationToken)
    {
        IReadOnlyList<int> configured = _layout.Config.SrBinBoundaries;
        if (configured == null)
        {
            return -1;
        }

        long[] stored = await _weights.ReadIntegersAsync(VoxCpm2AudioVaeLayout.BoundariesName, cancellationToken)
            .ConfigureAwait(false);
        bool same = stored.Length == configured.Count;
        for (int i = 0; same && i < stored.Length; i++)
        {
            same = stored[i] == configured[i];
        }

        if (!same)
        {
            throw new CheckpointFormatException("The audio VAE's " + VoxCpm2AudioVaeLayout.BoundariesName + " are [" +
                string.Join(", ", stored) + "] and its configuration's sr_bin_boundaries are [" +
                string.Join(", ", configured) + "]; which of the two the decoder was trained with is not decided.");
        }

        return _layout.Config.SampleRateIndex;
    }

    /// <summary><c>SampleRateConditionLayer</c> with <c>scale_bias</c>: one row of each table, per input channel.</summary>
    private async Task<string> ConditionAsync(VoxCpm2DecoderBlockLayout block, string x,
        CancellationToken cancellationToken)
    {
        int channels = block.InChannels;
        float[] scaleTable = await _weights.ReadAsync(block.ScaleTableName, cancellationToken).ConfigureAwait(false);
        float[] biasTable = await _weights.ReadAsync(block.BiasTableName, cancellationToken).ConfigureAwait(false);
        var scale = new float[channels];
        var bias = new float[channels];
        Array.Copy(scaleTable, (long)_bucket * channels, scale, 0, channels);
        Array.Copy(biasTable, (long)_bucket * channels, bias, 0, channels);
        string row = _bucket.ToString(CultureInfo.InvariantCulture);
        long[] shape = { 1, channels, 1 };
        string scaleName = await _writer.FloatAsync(block.ConditionModule + ".scale_embed.row" + row, shape, scale,
            cancellationToken).ConfigureAwait(false);
        string biasName = await _writer.FloatAsync(block.ConditionModule + ".bias_embed.row" + row, shape, bias,
            cancellationToken).ConfigureAwait(false);
        string scaled = _writer.Node("Mul", block.ConditionModule + ".Mul", new[] { x, scaleName });
        return _writer.Node("Add", block.ConditionModule + ".Add", new[] { scaled, biasName });
    }

    /// <summary><c>CausalResidualUnit.forward</c>: <c>x + block(x)</c>; the two lengths always agree.</summary>
    private async Task<string> ResidualAsync(VoxCpm2ResidualUnitLayout unit, string x,
        CancellationToken cancellationToken)
    {
        string y = await SnakeAsync(unit.FirstSnake, x, cancellationToken).ConfigureAwait(false);
        y = await ConvAsync(unit.DilatedConv, y, cancellationToken).ConfigureAwait(false);
        y = await SnakeAsync(unit.SecondSnake, y, cancellationToken).ConfigureAwait(false);
        y = await ConvAsync(unit.PointwiseConv, y, cancellationToken).ConfigureAwait(false);
        return _writer.Node("Add", unit.Module + ".Add", new[] { x, y });
    }

    /// <summary><c>snake(x, alpha)</c>: <c>x + (alpha + 1e-9).reciprocal() * sin(alpha * x).pow(2)</c>.</summary>
    private async Task<string> SnakeAsync(VoxCpm2SnakeLayout snake, string x, CancellationToken cancellationToken)
    {
        float[] alpha = await _weights.ReadAsync(snake.AlphaName, cancellationToken).ConfigureAwait(false);
        string alphaName = await _writer.FloatAsync(snake.AlphaName, snake.AlphaShape, alpha, cancellationToken)
            .ConfigureAwait(false);
        string reciprocal = await _writer.FloatAsync(snake.ReciprocalName, snake.AlphaShape,
            SnacSnakeLayout.Reciprocal(alpha), cancellationToken).ConfigureAwait(false);
        string scaled = _writer.Node("Mul", snake.Module + ".alpha_x.Mul", new[] { alphaName, x });
        string sine = _writer.Node("Sin", snake.Module + ".Sin", new[] { scaled });
        string square = _writer.Node("Mul", snake.Module + ".square.Mul", new[] { sine, sine });
        string term = _writer.Node("Mul", snake.Module + ".reciprocal.Mul", new[] { reciprocal, square });
        return _writer.Node("Add", snake.Module + ".Add", new[] { x, term });
    }

    /// <summary>A causal <c>Conv</c> or <c>ConvTranspose</c> with every attribute stated.</summary>
    private async Task<string> ConvAsync(VoxCpm2ConvLayout conv, string x, CancellationToken cancellationToken)
    {
        float[] weight = await _weights.ReadAsync(conv.WeightName, cancellationToken).ConfigureAwait(false);
        var inputs = new List<string>
        {
            x,
            await _writer.FloatAsync(conv.WeightName, conv.WeightShape, weight, cancellationToken).ConfigureAwait(false)
        };
        if (conv.HasBias)
        {
            float[] bias = await _weights.ReadAsync(conv.BiasName, cancellationToken).ConfigureAwait(false);
            inputs.Add(await _writer.FloatAsync(conv.BiasName, new long[] { conv.OutChannels }, bias,
                cancellationToken).ConfigureAwait(false));
        }

        var attributes = new List<OnnxAttributeProto>
        {
            VoxCpm2GraphWriter.Ints("dilations", conv.Dilation),
            VoxCpm2GraphWriter.Int("group", conv.Groups),
            VoxCpm2GraphWriter.Ints("kernel_shape", conv.Kernel)
        };
        if (conv.IsTransposed)
        {
            attributes.Add(VoxCpm2GraphWriter.Ints("output_padding", 0));
        }

        attributes.Add(VoxCpm2GraphWriter.Ints("pads", conv.Pads));
        attributes.Add(VoxCpm2GraphWriter.Ints("strides", conv.Stride));
        return _writer.Node(conv.OpType, conv.Module + "." + conv.OpType, inputs, attributes.ToArray());
    }
}
