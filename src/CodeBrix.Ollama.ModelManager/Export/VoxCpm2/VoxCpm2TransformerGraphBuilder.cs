using System;
using System.Collections.Generic;
using System.Threading;
using System.Threading.Tasks;
using CodeBrix.Ollama.Core;

namespace CodeBrix.Ollama.ModelManager; //was previously: src/voxcpm/modules/minicpm4/model.py@300e4260, src/voxcpm/model/voxcpm2.py@300e4260, src/voxcpm/modules/locenc/local_encoder.py@300e4260, src/voxcpm/modules/locdit/local_dit_v2.py@300e4260, src/voxcpm/modules/layers/scalar_quantization_layer.py@300e4260;

/// <summary>
/// Writes the six VoxCPM2 graphs that are not the audio VAE: the text embedding, the text-semantic language model,
/// the residual acoustic language model, the local encoder, the local diffusion transformer and the small heads
/// between them - node for node what the publisher's modules compute, on the operators the managed interpreter
/// implements.
/// </summary>
/// <remarks>
/// <para>
/// ONE DECODER LAYER (<c>MiniCPMDecoderLayer</c>, pre-norm, no residual scaling because <c>use_mup</c> is false) is:
/// the query, key and value projections as ONE linear of width <c>(heads + 2 * kv_heads) * head_dim</c>, packed
/// in that order; <c>GroupQueryAttention</c> [com.microsoft] on the packed tensor - query head <c>h</c> reads
/// key-value head <c>h / (heads / kv_heads)</c>, the scale is its default <c>1 / sqrt(head_dim)</c>, the rotary
/// embedding is applied to the query and key with caches half a head wide and NOT interleaved, which is MiniCPM's
/// <c>rotate_half</c>; the output projection; <c>SkipSimplifiedLayerNormalization</c> [com.microsoft], which adds
/// the attention's output to the residual stream (output 3) and normalizes the sum for the MLP (output 0); the
/// gated MLP <c>down(silu(gate(x)) * up(x))</c> with <c>silu(x) = x * sigmoid(x)</c>; and the next
/// <c>SkipSimplifiedLayerNormalization</c>, which adds the MLP's output and normalizes for the next layer - or, after
/// the last layer, with the stack's final norm. The first layer's input norm is
/// <c>SimplifiedLayerNormalization</c>. Every norm is <c>x / sqrt(mean(x^2) + eps) * w</c>.
/// </para>
/// <para>
/// THE LANGUAGE MODELS CARRY THEIR CACHE AS INPUTS AND OUTPUTS: per layer <c>past_key_values.{i}.key</c> and
/// <c>.value</c>, <c>[1, kv_heads, past, head_dim]</c>, in, and <c>present.{i}.key</c> and <c>.value</c>,
/// <c>[1, kv_heads, past + sequence, head_dim]</c>, out. The attention's <c>seqlens_k</c> (<c>past + sequence -
/// 1</c>) and <c>total_sequence_length</c> (<c>past + sequence</c>) are worked out inside the graph from the two
/// shapes, so a prefill is the same graph with a past of length nought and a step is the same graph with a
/// sequence of one. A first prompt is causal from position nought; a step sees every cached position and itself,
/// at rotary position <c>past</c>.
/// </para>
/// <para>
/// THE LOCAL ENCODER AND THE DIFFUSION TRANSFORMER ARE BIDIRECTIONAL and have no cache: their attention is
/// <c>GroupQueryAttention</c> with <c>causal = 0</c>, an attribute the managed interpreter implements, over
/// rotary positions nought onwards.
/// </para>
/// </remarks>
internal sealed class VoxCpm2TransformerGraphBuilder
{
    /// <summary>
    /// The constant the scalar quantizer's rounding adds and takes away again: <c>1.5 * 2^23</c>. A single-precision
    /// sum with it rounds to the nearest whole number, halves to even, which is <c>torch.round</c>, for any value
    /// smaller than <c>2^22</c> in magnitude - and the quantizer's values are at most its scale.
    /// </summary>
    internal const float RoundingConstant = 12582912f;

    private readonly VoxCpm2Config _config;
    private readonly IVoxCpm2Weights _weights;
    private readonly VoxCpm2LinearFormat _format;

    internal VoxCpm2TransformerGraphBuilder(VoxCpm2Config config, IVoxCpm2Weights weights,
        VoxCpm2LinearFormat format)
    {
        _config = config ?? throw new ArgumentNullException(nameof(config));
        _weights = weights ?? throw new ArgumentNullException(nameof(weights));
        _format = format;
    }

    /// <summary>
    /// <c>base_lm.embed_tokens</c>: token ids <c>[1, sequence]</c> to embeddings <c>[1, sequence, hidden]</c>,
    /// unscaled (<c>scale_emb</c> applies only with <c>use_mup</c>).
    /// </summary>
    internal async Task BuildTextEmbeddingAsync(VoxCpm2GraphWriter writer, CancellationToken cancellationToken)
    {
        int hidden = _config.BaseLm.HiddenSize;
        string ids = writer.Input(VoxCpm2GraphNames.InputIds, OnnxTensorDataType.Int64, 1L,
            VoxCpm2GraphNames.SequenceLength);
        long length = (long)_config.VocabSize * hidden * sizeof(float);
        string table = await writer.StreamedAsync(VoxCpm2ModelLayout.EmbedTokens, OnnxTensorDataType.Float,
            new long[] { _config.VocabSize, hidden }, length,
            (stream, token) => _weights.CopyFloatsAsync(VoxCpm2ModelLayout.EmbedTokens, stream, token),
            cancellationToken).ConfigureAwait(false);
        writer.NodeTo("Gather", "base_lm.embed_tokens.Gather", new[] { table, ids }, VoxCpm2GraphNames.InputsEmbeds,
            VoxCpm2GraphWriter.Int("axis", 0));
        writer.Output(VoxCpm2GraphNames.InputsEmbeds, OnnxTensorDataType.Float, 1L, VoxCpm2GraphNames.SequenceLength,
            (long)hidden);
    }

    /// <summary>
    /// The text-semantic language model: embeddings in, the final-normed hidden states and the scalar quantizer's
    /// output for every position out, with the key-value cache in and out.
    /// </summary>
    internal async Task BuildBaseLmAsync(VoxCpm2GraphWriter writer, CancellationToken cancellationToken)
    {
        VoxCpm2StackConfig stack = _config.BaseLm;
        int hidden = stack.HiddenSize;
        string embeds = writer.Input(VoxCpm2GraphNames.InputsEmbeds, OnnxTensorDataType.Float, 1L,
            VoxCpm2GraphNames.SequenceLength, (long)hidden);
        DeclarePast(writer, stack);
        CacheLengths lengths = CachedLengths(writer, stack, embeds);
        string hiddenStates = await StackAsync(writer, stack, embeds, lengths, true, VoxCpm2GraphNames.HiddenStates,
            cancellationToken).ConfigureAwait(false);

        //ScalarQuantizationLayer, inference branch: out_proj(round(tanh(in_proj(h)) * scale) / scale).
        string latent = await ProjectionAsync(writer, "fsq_layer.in_proj", hiddenStates, true, cancellationToken)
            .ConfigureAwait(false);
        string squashed = writer.Node("Tanh", "fsq_layer.Tanh", new[] { latent });
        string scale = writer.FloatScalar("fsq_layer.scale", _config.FsqScale);
        string magic = writer.FloatScalar("fsq_layer.round_constant", RoundingConstant);
        string scaled = writer.Node("Mul", "fsq_layer.scale.Mul", new[] { squashed, scale });
        string shifted = writer.Node("Add", "fsq_layer.round.Add", new[] { scaled, magic });
        string rounded = writer.Node("Sub", "fsq_layer.round.Sub", new[] { shifted, magic });
        string levels = writer.Node("Div", "fsq_layer.scale.Div", new[] { rounded, scale });
        await ProjectionAsync(writer, "fsq_layer.out_proj", levels, true, cancellationToken,
            VoxCpm2GraphNames.FsqHiddenStates).ConfigureAwait(false);

        writer.Output(VoxCpm2GraphNames.HiddenStates, OnnxTensorDataType.Float, 1L, VoxCpm2GraphNames.SequenceLength,
            (long)hidden);
        writer.Output(VoxCpm2GraphNames.FsqHiddenStates, OnnxTensorDataType.Float, 1L,
            VoxCpm2GraphNames.SequenceLength, (long)hidden);
        DeclarePresent(writer, stack);
    }

    /// <summary>
    /// The residual acoustic language model with <c>fusion_concat_proj</c> in front of it: the text-semantic
    /// model's output and the audio embedding in, concatenated in that order and projected, and the final-normed
    /// hidden states out, with the key-value cache in and out.
    /// </summary>
    internal async Task BuildResidualLmAsync(VoxCpm2GraphWriter writer, CancellationToken cancellationToken)
    {
        VoxCpm2StackConfig stack = _config.ResidualLm;
        int hidden = stack.HiddenSize;
        string lm = writer.Input(VoxCpm2GraphNames.LmHiddenStates, OnnxTensorDataType.Float, 1L,
            VoxCpm2GraphNames.SequenceLength, (long)hidden);
        string audio = writer.Input(VoxCpm2GraphNames.AudioEmbeds, OnnxTensorDataType.Float, 1L,
            VoxCpm2GraphNames.SequenceLength, (long)hidden);
        DeclarePast(writer, stack);
        string joined = writer.Node("Concat", "fusion_concat_proj.Concat", new[] { lm, audio },
            VoxCpm2GraphWriter.Int("axis", -1));
        string fused = await ProjectionAsync(writer, "fusion_concat_proj", joined, true, cancellationToken)
            .ConfigureAwait(false);
        CacheLengths lengths = CachedLengths(writer, stack, fused);
        await StackAsync(writer, stack, fused, lengths, true, VoxCpm2GraphNames.HiddenStates, cancellationToken)
            .ConfigureAwait(false);
        writer.Output(VoxCpm2GraphNames.HiddenStates, OnnxTensorDataType.Float, 1L, VoxCpm2GraphNames.SequenceLength,
            (long)hidden);
        DeclarePresent(writer, stack);
    }

    /// <summary>
    /// <c>VoxCPMLocEnc</c> and <c>enc_to_lm_proj</c>: patches <c>[N, patch, feat]</c> in, one embedding per patch
    /// in the language models' width <c>[N, hidden]</c> out - the class token's output.
    /// </summary>
    internal async Task BuildLocalEncoderAsync(VoxCpm2GraphWriter writer, CancellationToken cancellationToken)
    {
        VoxCpm2StackConfig stack = _config.LocalEncoder;
        int width = stack.HiddenSize;
        string features = writer.Input(VoxCpm2GraphNames.AudioFeatures, OnnxTensorDataType.Float,
            VoxCpm2GraphNames.Patches, (long)_config.PatchSize, (long)_config.FeatureDim);
        string projected = await ProjectionAsync(writer, "feat_encoder.in_proj", features, true, cancellationToken)
            .ConfigureAwait(false);

        //special_token [1, 1, 1, width] broadcast to one class token per patch, in front of the patch's frames.
        float[] special = await _weights.ReadAsync(VoxCpm2ModelLayout.EncoderSpecialToken, cancellationToken)
            .ConfigureAwait(false);
        string token = await writer.FloatAsync(VoxCpm2ModelLayout.EncoderSpecialToken, new long[] { 1, 1, width },
            special, cancellationToken).ConfigureAwait(false);
        string patches = writer.Node("Shape", "feat_encoder.patches.Shape", new[] { features },
            VoxCpm2GraphWriter.Int("end", 1), VoxCpm2GraphWriter.Int("start", 0));
        string tail = writer.Int64s("feat_encoder.special_token.tail_shape", 1, width);
        string shape = writer.Node("Concat", "feat_encoder.special_token.shape.Concat", new[] { patches, tail },
            VoxCpm2GraphWriter.Int("axis", 0));
        string tokens = writer.Node("Expand", "feat_encoder.special_token.Expand", new[] { token, shape });
        string sequence = writer.Node("Concat", "feat_encoder.Concat", new[] { tokens, projected },
            VoxCpm2GraphWriter.Int("axis", 1));

        CacheLengths lengths = BatchedLengths(writer, stack, sequence);
        string encoded = await StackAsync(writer, stack, sequence, lengths, false, null, cancellationToken)
            .ConfigureAwait(false);
        string first = writer.Int64Scalar("feat_encoder.cls_index", 0);
        string cls = writer.Node("Gather", "feat_encoder.cls.Gather", new[] { encoded, first },
            VoxCpm2GraphWriter.Int("axis", 1));
        await ProjectionAsync(writer, "enc_to_lm_proj", cls, true, cancellationToken, VoxCpm2GraphNames.AudioEmbeds)
            .ConfigureAwait(false);
        writer.Output(VoxCpm2GraphNames.AudioEmbeds, OnnxTensorDataType.Float, VoxCpm2GraphNames.Patches,
            (long)_config.BaseLm.HiddenSize);
    }

    /// <summary>
    /// <c>VoxCPMLocDiT</c> (V2), the velocity estimator: the noisy patch <c>x</c> and the previous patch
    /// <c>cond</c>, both <c>[B, feat, patch]</c>, the conditioning <c>mu</c> <c>[B, 2 * dit_hidden]</c> and the
    /// time step <c>t</c> <c>[B]</c> in, the velocity <c>[B, feat, patch]</c> out. The second time step of the
    /// publisher's code is always nought at inference, so <c>delta_time_mlp(sinus(0))</c> is folded into one
    /// constant vector here.
    /// </summary>
    internal async Task BuildLocalDitAsync(VoxCpm2GraphWriter writer, CancellationToken cancellationToken)
    {
        VoxCpm2StackConfig stack = _config.LocalDit;
        int width = stack.HiddenSize;
        int patch = _config.PatchSize;
        int feat = _config.FeatureDim;
        const string module = VoxCpm2ModelLayout.DitModule;

        string x = writer.Input(VoxCpm2GraphNames.DitX, OnnxTensorDataType.Float, VoxCpm2GraphNames.Batch, (long)feat,
            (long)patch);
        string mu = writer.Input(VoxCpm2GraphNames.DitMu, OnnxTensorDataType.Float, VoxCpm2GraphNames.Batch,
            2L * width);
        string t = writer.Input(VoxCpm2GraphNames.DitT, OnnxTensorDataType.Float, VoxCpm2GraphNames.Batch);
        string cond = writer.Input(VoxCpm2GraphNames.DitCond, OnnxTensorDataType.Float, VoxCpm2GraphNames.Batch,
            (long)feat, (long)patch);

        string xFrames = writer.Node("Transpose", module + ".x.Transpose", new[] { x },
            VoxCpm2GraphWriter.Ints("perm", 0, 2, 1));
        string xs = await ProjectionAsync(writer, module + ".in_proj", xFrames, true, cancellationToken)
            .ConfigureAwait(false);
        string condFrames = writer.Node("Transpose", module + ".cond.Transpose", new[] { cond },
            VoxCpm2GraphWriter.Ints("perm", 0, 2, 1));
        string cs = await ProjectionAsync(writer, module + ".cond_proj", condFrames, true, cancellationToken)
            .ConfigureAwait(false);

        //SinusoidalPosEmb(t): [sin((1000 t) f_j), cos((1000 t) f_j)], then time_mlp, then + delta_time_mlp(sinus(0)).
        string axisOne = writer.Int64s(module + ".unsqueeze_axis_1", 1);
        string column = writer.Node("Unsqueeze", module + ".t.Unsqueeze", new[] { t, axisOne });
        string timeScale = writer.FloatScalar(module + ".time_embeddings.scale", VoxCpm2Rope.TimeScale);
        string frequencies = await writer.FloatAsync(module + ".time_embeddings.frequencies",
            new long[] { 1, width / 2 }, VoxCpm2Rope.TimeFrequencies(width), cancellationToken).ConfigureAwait(false);
        string scaledTime = writer.Node("Mul", module + ".time_embeddings.scale.Mul", new[] { column, timeScale });
        string angles = writer.Node("Mul", module + ".time_embeddings.Mul", new[] { scaledTime, frequencies });
        string sines = writer.Node("Sin", module + ".time_embeddings.Sin", new[] { angles });
        string cosines = writer.Node("Cos", module + ".time_embeddings.Cos", new[] { angles });
        string sinus = writer.Node("Concat", module + ".time_embeddings.Concat", new[] { sines, cosines },
            VoxCpm2GraphWriter.Int("axis", -1));
        string hiddenTime = await ProjectionAsync(writer, module + ".time_mlp.linear_1", sinus, true,
            cancellationToken).ConfigureAwait(false);
        string activated = Silu(writer, module + ".time_mlp.act", hiddenTime);
        string timeEmbedding = await ProjectionAsync(writer, module + ".time_mlp.linear_2", activated, true,
            cancellationToken).ConfigureAwait(false);
        float[] delta = await DeltaTimeConstantAsync(width, cancellationToken).ConfigureAwait(false);
        string deltaName = await writer.FloatAsync(module + ".delta_time_mlp.constant", new long[] { width }, delta,
            cancellationToken).ConfigureAwait(false);
        string summed = writer.Node("Add", module + ".t.Add", new[] { timeEmbedding, deltaName });
        string timeToken = writer.Node("Unsqueeze", module + ".t_token.Unsqueeze", new[] { summed, axisOne });

        //mu.view(N, 2, width): token 0 is lm_to_dit_proj(lm_hidden), token 1 res_to_dit_proj(residual_hidden).
        string muShape = writer.Int64s(module + ".mu_shape", 0, 2, width);
        string muTokens = writer.Node("Reshape", module + ".mu.Reshape", new[] { mu, muShape });
        string sequence = writer.Node("Concat", module + ".Concat", new[] { muTokens, timeToken, cs, xs },
            VoxCpm2GraphWriter.Int("axis", 1));

        CacheLengths lengths = BatchedLengths(writer, stack, sequence);
        string decoded = await StackAsync(writer, stack, sequence, lengths, false, null, cancellationToken)
            .ConfigureAwait(false);

        //hidden[:, prefix + 2 + 1:, :] - the noisy patch's frames - then out_proj and back to [B, feat, patch].
        string starts = writer.Int64s(module + ".slice_starts", 3 + patch);
        string ends = writer.Int64s(module + ".slice_ends", 3 + (2 * patch));
        string sliced = writer.Node("Slice", module + ".x_frames.Slice", new[] { decoded, starts, ends, axisOne });
        string velocity = await ProjectionAsync(writer, module + ".out_proj", sliced, true, cancellationToken)
            .ConfigureAwait(false);
        writer.NodeTo("Transpose", module + ".velocity.Transpose", new[] { velocity }, VoxCpm2GraphNames.Velocity,
            VoxCpm2GraphWriter.Ints("perm", 0, 2, 1));
        writer.Output(VoxCpm2GraphNames.Velocity, OnnxTensorDataType.Float, VoxCpm2GraphNames.Batch, (long)feat,
            (long)patch);
    }

    /// <summary>
    /// The heads read at the top of every step from the two language models' last hidden states: the diffusion
    /// conditioning <c>concat(lm_to_dit_proj(lm_hidden), res_to_dit_proj(residual_hidden))</c> and the stop
    /// logits <c>stop_head(silu(stop_proj(lm_hidden)))</c>.
    /// </summary>
    internal async Task BuildHeadsAsync(VoxCpm2GraphWriter writer, CancellationToken cancellationToken)
    {
        int hidden = _config.BaseLm.HiddenSize;
        string lm = writer.Input(VoxCpm2GraphNames.LmHidden, OnnxTensorDataType.Float, VoxCpm2GraphNames.Batch,
            (long)hidden);
        string residual = writer.Input(VoxCpm2GraphNames.ResidualHidden, OnnxTensorDataType.Float,
            VoxCpm2GraphNames.Batch, (long)hidden);
        string first = await ProjectionAsync(writer, "lm_to_dit_proj", lm, true, cancellationToken)
            .ConfigureAwait(false);
        string second = await ProjectionAsync(writer, "res_to_dit_proj", residual, true, cancellationToken)
            .ConfigureAwait(false);
        writer.NodeTo("Concat", "dit_hidden.Concat", new[] { first, second }, VoxCpm2GraphNames.DitMuOutput,
            VoxCpm2GraphWriter.Int("axis", -1));
        string stop = await ProjectionAsync(writer, "stop_proj", lm, true, cancellationToken).ConfigureAwait(false);
        string activated = Silu(writer, "stop_actn", stop);
        await ProjectionAsync(writer, "stop_head", activated, false, cancellationToken, VoxCpm2GraphNames.StopLogits)
            .ConfigureAwait(false);
        writer.Output(VoxCpm2GraphNames.DitMuOutput, OnnxTensorDataType.Float, VoxCpm2GraphNames.Batch,
            2L * _config.LocalDit.HiddenSize);
        writer.Output(VoxCpm2GraphNames.StopLogits, OnnxTensorDataType.Float, VoxCpm2GraphNames.Batch, 2L);
    }

    /// <summary>
    /// <c>delta_time_mlp(sinus(0))</c>, which is the same vector on every call: worked out once here, in double
    /// precision, from the two linear layers.
    /// </summary>
    internal async Task<float[]> DeltaTimeConstantAsync(int width, CancellationToken cancellationToken)
    {
        const string module = VoxCpm2ModelLayout.DitModule + ".delta_time_mlp";
        double[] input = VoxCpm2Rope.TimeEmbedding(0, width);
        float[] w1 = await _weights.ReadAsync(module + ".linear_1.weight", cancellationToken).ConfigureAwait(false);
        float[] b1 = await _weights.ReadAsync(module + ".linear_1.bias", cancellationToken).ConfigureAwait(false);
        float[] w2 = await _weights.ReadAsync(module + ".linear_2.weight", cancellationToken).ConfigureAwait(false);
        float[] b2 = await _weights.ReadAsync(module + ".linear_2.bias", cancellationToken).ConfigureAwait(false);
        double[] hidden = Linear(w1, b1, input, width);
        for (int i = 0; i < hidden.Length; i++)
        {
            hidden[i] = hidden[i] / (1 + Math.Exp(-hidden[i]));
        }

        double[] output = Linear(w2, b2, hidden, width);
        var result = new float[width];
        for (int i = 0; i < width; i++)
        {
            result[i] = (float)output[i];
        }

        return result;
    }

    private static double[] Linear(float[] weight, float[] bias, double[] input, int width)
    {
        int k = input.Length;
        var output = new double[width];
        for (int n = 0; n < width; n++)
        {
            double sum = bias[n];
            long row = (long)n * k;
            for (int i = 0; i < k; i++)
            {
                sum += weight[row + i] * input[i];
            }

            output[n] = sum;
        }

        return output;
    }

    /// <summary>The attention lengths of one call, as int32 tensors in the graph.</summary>
    private readonly struct CacheLengths
    {
        internal CacheLengths(string sequenceLengths, string total, string pastKey0)
        {
            SequenceLengths = sequenceLengths;
            Total = total;
            PastKey0 = pastKey0;
        }

        internal string SequenceLengths { get; }

        internal string Total { get; }

        internal string PastKey0 { get; }
    }

    private static void DeclarePast(VoxCpm2GraphWriter writer, VoxCpm2StackConfig stack)
    {
        for (int layer = 0; layer < stack.Layers; layer++)
        {
            writer.Input(VoxCpm2GraphNames.PastKey(layer), OnnxTensorDataType.Float, 1L, (long)stack.KeyValueHeads,
                VoxCpm2GraphNames.PastSequenceLength, (long)stack.HeadDim);
            writer.Input(VoxCpm2GraphNames.PastValue(layer), OnnxTensorDataType.Float, 1L, (long)stack.KeyValueHeads,
                VoxCpm2GraphNames.PastSequenceLength, (long)stack.HeadDim);
        }
    }

    private static void DeclarePresent(VoxCpm2GraphWriter writer, VoxCpm2StackConfig stack)
    {
        for (int layer = 0; layer < stack.Layers; layer++)
        {
            writer.Output(VoxCpm2GraphNames.PresentKey(layer), OnnxTensorDataType.Float, 1L,
                (long)stack.KeyValueHeads, VoxCpm2GraphNames.TotalSequenceLength, (long)stack.HeadDim);
            writer.Output(VoxCpm2GraphNames.PresentValue(layer), OnnxTensorDataType.Float, 1L,
                (long)stack.KeyValueHeads, VoxCpm2GraphNames.TotalSequenceLength, (long)stack.HeadDim);
        }
    }

    /// <summary>
    /// <c>total_sequence_length = past + sequence</c> and <c>seqlens_k = total - 1</c> for a batch of one, from the
    /// shapes of the first layer's past key and of the stack's input.
    /// </summary>
    private static CacheLengths CachedLengths(VoxCpm2GraphWriter writer, VoxCpm2StackConfig stack, string input)
    {
        string module = stack.Module + ".attention_lengths";
        string past = writer.Node("Shape", module + ".past.Shape", new[] { VoxCpm2GraphNames.PastKey(0) },
            VoxCpm2GraphWriter.Int("end", 3), VoxCpm2GraphWriter.Int("start", 2));
        string sequence = writer.Node("Shape", module + ".sequence.Shape", new[] { input },
            VoxCpm2GraphWriter.Int("end", 2), VoxCpm2GraphWriter.Int("start", 1));
        string total = writer.Node("Add", module + ".total.Add", new[] { past, sequence });
        string one = writer.Int64s(module + ".one", 1);
        string last = writer.Node("Sub", module + ".last.Sub", new[] { total, one });
        string total32 = writer.Node("Cast", module + ".total.Cast", new[] { total },
            VoxCpm2GraphWriter.Int("to", (long)OnnxTensorDataType.Int32));
        string last32 = writer.Node("Cast", module + ".seqlens_k.Cast", new[] { last },
            VoxCpm2GraphWriter.Int("to", (long)OnnxTensorDataType.Int32));
        return new CacheLengths(last32, total32, VoxCpm2GraphNames.PastKey(0));
    }

    /// <summary>
    /// <c>total_sequence_length = sequence</c> and <c>seqlens_k = sequence - 1</c> for every item of a batch, for a
    /// stack with no cache.
    /// </summary>
    private static CacheLengths BatchedLengths(VoxCpm2GraphWriter writer, VoxCpm2StackConfig stack, string input)
    {
        string module = stack.Module + ".attention_lengths";
        string batch = writer.Node("Shape", module + ".batch.Shape", new[] { input },
            VoxCpm2GraphWriter.Int("end", 1), VoxCpm2GraphWriter.Int("start", 0));
        string sequence = writer.Node("Shape", module + ".sequence.Shape", new[] { input },
            VoxCpm2GraphWriter.Int("end", 2), VoxCpm2GraphWriter.Int("start", 1));
        string one = writer.Int64s(module + ".one", 1);
        string last = writer.Node("Sub", module + ".last.Sub", new[] { sequence, one });
        string every = writer.Node("Expand", module + ".last.Expand", new[] { last, batch });
        string total32 = writer.Node("Cast", module + ".total.Cast", new[] { sequence },
            VoxCpm2GraphWriter.Int("to", (long)OnnxTensorDataType.Int32));
        string last32 = writer.Node("Cast", module + ".seqlens_k.Cast", new[] { every },
            VoxCpm2GraphWriter.Int("to", (long)OnnxTensorDataType.Int32));
        return new CacheLengths(last32, total32, null);
    }

    /// <summary>
    /// One <c>MiniCPMModel</c> without its embedding: every decoder layer and the final norm, returning the final
    /// norm's output.
    /// </summary>
    private async Task<string> StackAsync(VoxCpm2GraphWriter writer, VoxCpm2StackConfig stack, string input,
        CacheLengths lengths, bool cached, string outputName, CancellationToken cancellationToken)
    {
        string cosine = null;
        string sine = null;
        if (stack.Rope)
        {
            int positions = cached ? _config.MaxLength
                : string.Equals(stack.Module, _config.LocalEncoder.Module, StringComparison.Ordinal)
                    ? _config.LocalEncoderPositions
                    : _config.LocalDitPositions;
            VoxCpm2Rope.Caches(_config.Rope, stack.HeadDim, positions, out float[] cos, out float[] sin);
            long[] shape = { positions, stack.HeadDim / 2 };
            cosine = await writer.FloatAsync(stack.Module + ".rope.cos_cache", shape, cos, cancellationToken)
                .ConfigureAwait(false);
            sine = await writer.FloatAsync(stack.Module + ".rope.sin_cache", shape, sin, cancellationToken)
                .ConfigureAwait(false);
        }

        float[] firstNorm = await _weights.ReadAsync(stack.LayerPrefix(0) + ".input_layernorm.weight",
            cancellationToken).ConfigureAwait(false);
        string firstGamma = await writer.FloatAsync(stack.LayerPrefix(0) + ".input_layernorm.weight",
            new long[] { stack.HiddenSize }, firstNorm, cancellationToken).ConfigureAwait(false);
        string normed = writer.Node("SimplifiedLayerNormalization", stack.LayerPrefix(0) + ".input_layernorm",
            new[] { input, firstGamma }, VoxCpm2GraphWriter.Int("axis", -1),
            VoxCpm2GraphWriter.Float("epsilon", stack.Epsilon));
        string residual = input;
        string result = null;

        for (int layer = 0; layer < stack.Layers; layer++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            string prefix = stack.LayerPrefix(layer);
            string qkv = await StackLinearAsync(writer, prefix + ".self_attn.qkv_proj", normed,
                new[]
                {
                    prefix + ".self_attn.q_proj.weight", prefix + ".self_attn.k_proj.weight",
                    prefix + ".self_attn.v_proj.weight"
                },
                stack.HiddenSize, cancellationToken).ConfigureAwait(false);

            var attentionInputs = new List<string>
            {
                qkv, string.Empty, string.Empty,
                cached ? VoxCpm2GraphNames.PastKey(layer) : string.Empty,
                cached ? VoxCpm2GraphNames.PastValue(layer) : string.Empty,
                lengths.SequenceLengths, lengths.Total
            };
            if (stack.Rope)
            {
                attentionInputs.Add(cosine);
                attentionInputs.Add(sine);
            }

            var attributes = new List<OnnxAttributeProto>();
            if (!stack.Causal)
            {
                attributes.Add(VoxCpm2GraphWriter.Int("causal", 0));
            }

            attributes.Add(VoxCpm2GraphWriter.Int("do_rotary", stack.Rope ? 1 : 0));
            attributes.Add(VoxCpm2GraphWriter.Int("kv_num_heads", stack.KeyValueHeads));
            attributes.Add(VoxCpm2GraphWriter.Int("num_heads", stack.Heads));
            if (stack.Rope)
            {
                attributes.Add(VoxCpm2GraphWriter.Int("rotary_interleaved", 0));
            }

            string attentionName = prefix + ".self_attn.GroupQueryAttention";
            IReadOnlyList<string> attention = writer.Node("GroupQueryAttention", VoxCpm2GraphWriter.ContribDomain,
                attentionName, attentionInputs,
                new[]
                {
                    attentionName + VoxCpm2GraphWriter.OutputSuffix,
                    cached ? VoxCpm2GraphNames.PresentKey(layer) : attentionName + ".present_key",
                    cached ? VoxCpm2GraphNames.PresentValue(layer) : attentionName + ".present_value"
                },
                attributes.ToArray());

            string projected = await StackLinearAsync(writer, prefix + ".self_attn.o_proj", attention[0],
                new[] { prefix + ".self_attn.o_proj.weight" }, stack.QueryWidth, cancellationToken)
                .ConfigureAwait(false);
            string postGamma = await NormWeightAsync(writer, prefix + ".post_attention_layernorm.weight",
                stack.HiddenSize, cancellationToken).ConfigureAwait(false);
            string postName = prefix + ".post_attention_layernorm";
            IReadOnlyList<string> post = writer.Node("SkipSimplifiedLayerNormalization",
                VoxCpm2GraphWriter.ContribDomain, postName, new[] { projected, residual, postGamma },
                new[] { postName + VoxCpm2GraphWriter.OutputSuffix, string.Empty, string.Empty, postName + ".sum" },
                VoxCpm2GraphWriter.Float("epsilon", stack.Epsilon));
            string afterAttention = post[3];

            string gate = await StackLinearAsync(writer, prefix + ".mlp.gate_proj", post[0],
                new[] { prefix + ".mlp.gate_proj.weight" }, stack.HiddenSize, cancellationToken).ConfigureAwait(false);
            string up = await StackLinearAsync(writer, prefix + ".mlp.up_proj", post[0],
                new[] { prefix + ".mlp.up_proj.weight" }, stack.HiddenSize, cancellationToken).ConfigureAwait(false);
            string activated = Silu(writer, prefix + ".mlp.act_fn", gate);
            string product = writer.Node("Mul", prefix + ".mlp.Mul", new[] { activated, up });
            string down = await StackLinearAsync(writer, prefix + ".mlp.down_proj", product,
                new[] { prefix + ".mlp.down_proj.weight" }, stack.IntermediateSize, cancellationToken)
                .ConfigureAwait(false);

            bool last = layer == stack.Layers - 1;
            string nextGammaName = last ? stack.NormName : stack.LayerPrefix(layer + 1) + ".input_layernorm.weight";
            string nextGamma = await NormWeightAsync(writer, nextGammaName, stack.HiddenSize, cancellationToken)
                .ConfigureAwait(false);
            string nextName = last ? stack.Module + ".norm" : stack.LayerPrefix(layer + 1) + ".input_layernorm";
            string normedOutput = last && outputName != null ? outputName : nextName + VoxCpm2GraphWriter.OutputSuffix;
            IReadOnlyList<string> next = writer.Node("SkipSimplifiedLayerNormalization",
                VoxCpm2GraphWriter.ContribDomain, nextName, new[] { down, afterAttention, nextGamma },
                last
                    ? new[] { normedOutput }
                    : new[] { normedOutput, string.Empty, string.Empty, nextName + ".sum" },
                VoxCpm2GraphWriter.Float("epsilon", stack.Epsilon));
            normed = next[0];
            if (!last)
            {
                residual = next[3];
            }
            else
            {
                result = next[0];
            }
        }

        return result;
    }

    private async Task<string> NormWeightAsync(VoxCpm2GraphWriter writer, string name, int width,
        CancellationToken cancellationToken)
    {
        float[] values = await _weights.ReadAsync(name, cancellationToken).ConfigureAwait(false);
        return await writer.FloatAsync(name, new long[] { width }, values, cancellationToken).ConfigureAwait(false);
    }

    /// <summary>
    /// One of a transformer stack's linear layers, from one or more <c>[out_i, k]</c> weights stacked along the
    /// output: <c>MatMulNBits</c> at eight bits, or <c>MatMul</c> against the transposed weight at single precision.
    /// No bias - MiniCPM's attention and MLP have none.
    /// </summary>
    private async Task<string> StackLinearAsync(VoxCpm2GraphWriter writer, string module, string input,
        IReadOnlyList<string> weightNames, int k, CancellationToken cancellationToken)
    {
        var rows = new int[weightNames.Count];
        int total = 0;
        for (int i = 0; i < weightNames.Count; i++)
        {
            IReadOnlyList<long> shape = _weights.ShapeOf(weightNames[i]);
            if (shape.Count != 2 || shape[1] != k)
            {
                throw new InvalidOperationException("The weight " + weightNames[i] + " is not [out, " + k + "].");
            }

            rows[i] = checked((int)shape[0]);
            total = checked(total + rows[i]);
        }

        if (_format == VoxCpm2LinearFormat.Int8)
        {
            int blocks = VoxCpm2BlockQuantizer.BlockCount(k);
            var packed = new byte[(long)total * blocks * VoxCpm2BlockQuantizer.BlockSize];
            var scales = new float[(long)total * blocks];
            long row = 0;
            for (int i = 0; i < weightNames.Count; i++)
            {
                float[] values = await _weights.ReadAsync(weightNames[i], cancellationToken).ConfigureAwait(false);
                VoxCpm2BlockQuantizer.Quantize(values, rows[i], k, packed,
                    row * blocks * VoxCpm2BlockQuantizer.BlockSize, scales, row * blocks);
                row += rows[i];
            }

            string b = await writer.BytesAsync(module + ".MatMulNBits.B", OnnxTensorDataType.UInt8,
                new long[] { total, blocks, VoxCpm2BlockQuantizer.BlockSize }, packed, cancellationToken)
                .ConfigureAwait(false);
            string s = await writer.FloatAsync(module + ".MatMulNBits.scales", new long[] { total, blocks }, scales,
                cancellationToken).ConfigureAwait(false);
            return writer.Node("MatMulNBits", VoxCpm2GraphWriter.ContribDomain, module + ".MatMulNBits",
                new[] { input, b, s }, new[] { module + ".MatMulNBits" + VoxCpm2GraphWriter.OutputSuffix },
                VoxCpm2GraphWriter.Int("K", k), VoxCpm2GraphWriter.Int("N", total),
                VoxCpm2GraphWriter.Int("bits", VoxCpm2BlockQuantizer.Bits),
                VoxCpm2GraphWriter.Int("block_size", VoxCpm2BlockQuantizer.BlockSize))[0];
        }

        var transposed = new float[(long)k * total];
        int offset = 0;
        for (int i = 0; i < weightNames.Count; i++)
        {
            float[] values = await _weights.ReadAsync(weightNames[i], cancellationToken).ConfigureAwait(false);
            Transpose(values, rows[i], k, transposed, total, offset);
            offset += rows[i];
        }

        string weight = await writer.FloatAsync(module + ".weight.transposed", new long[] { k, total }, transposed,
            cancellationToken).ConfigureAwait(false);
        return writer.Node("MatMul", module + ".MatMul", new[] { input, weight });
    }

    /// <summary>
    /// A projection between the parts, always single precision: <c>MatMul</c> against the transposed
    /// <c>[out, in]</c> weight, then <c>Add</c> of the bias when it has one.
    /// </summary>
    private async Task<string> ProjectionAsync(VoxCpm2GraphWriter writer, string module, string input, bool bias,
        CancellationToken cancellationToken, string outputName = null)
    {
        string weightName = module + ".weight";
        IReadOnlyList<long> shape = _weights.ShapeOf(weightName);
        int n = checked((int)shape[0]);
        int k = checked((int)shape[1]);
        float[] values = await _weights.ReadAsync(weightName, cancellationToken).ConfigureAwait(false);
        var transposed = new float[(long)k * n];
        Transpose(values, n, k, transposed, n, 0);
        string weight = await writer.FloatAsync(module + ".weight.transposed", new long[] { k, n }, transposed,
            cancellationToken).ConfigureAwait(false);
        if (!bias)
        {
            return outputName == null
                ? writer.Node("MatMul", module + ".MatMul", new[] { input, weight })
                : writer.NodeTo("MatMul", module + ".MatMul", new[] { input, weight }, outputName);
        }

        string product = writer.Node("MatMul", module + ".MatMul", new[] { input, weight });
        float[] biasValues = await _weights.ReadAsync(module + ".bias", cancellationToken).ConfigureAwait(false);
        string biasName = await writer.FloatAsync(module + ".bias", new long[] { n }, biasValues, cancellationToken)
            .ConfigureAwait(false);
        return outputName == null
            ? writer.Node("Add", module + ".Add", new[] { product, biasName })
            : writer.NodeTo("Add", module + ".Add", new[] { product, biasName }, outputName);
    }

    private static string Silu(VoxCpm2GraphWriter writer, string module, string input)
    {
        string sigmoid = writer.Node("Sigmoid", module + ".Sigmoid", new[] { input });
        return writer.Node("Mul", module + ".Mul", new[] { input, sigmoid });
    }

    /// <summary>Writes <c>[rows, k]</c> into columns <c>offset..offset+rows</c> of a <c>[k, width]</c> matrix.</summary>
    private static void Transpose(float[] source, int rows, int k, float[] target, int width, int offset)
    {
        for (int r = 0; r < rows; r++)
        {
            long from = (long)r * k;
            for (int c = 0; c < k; c++)
            {
                target[((long)c * width) + offset + r] = source[from + c];
            }
        }
    }
}
