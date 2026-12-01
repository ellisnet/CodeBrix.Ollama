using System;
using System.Collections.Generic;
using System.Globalization;
using System.Threading;
using System.Threading.Tasks;

namespace CodeBrix.Ollama.ModelManager; //was previously: conversion/qwen3tts.py@b12891, gguf-py/gguf/tensor_mapping.py@b12891;

/// <summary>
/// The second of Qwen3-TTS's two GGUF files, the multimodal projector (<c>clip</c> architecture, type
/// <c>mmproj</c>) the engine's multimodal library loads beside the backbone: the code predictor that turns each
/// generated frame into its sixteen codes, the speech tokenizer's decoder that turns codes into audio, and - for
/// the Base variant only - the speaker encoder and the speech tokenizer's encoder that voice cloning uses.
/// </summary>
/// <remarks>
/// <para>
/// WITHOUT A SPEAKER ENCODER the projector is a GENERATION-ONLY one, which the engine's loader accepts: it says
/// <c>clip.has_audio_encoder = false</c>, writes none of the audio encoder's keys and none of its tensors, and
/// leaves out the reference encoder too - that encoder only ever turns a speaker reference into codes, and a
/// projector with no speaker encoder can never be given one. The engine's own converter stops on such a
/// checkpoint; this is the projector it would write if it went on.
/// </para>
/// <para>
/// THE TRANSFORMS are the engine converter's. The fifteen code-predictor embeddings, and its fifteen heads, are
/// stacked into one tensor each. A one-by-one convolution of the quantizer is written as the matrix it is. A
/// codebook is <c>embedding_sum / max(cluster_usage, 1e-5)</c>, row by row, and the fifteen acoustic ones are
/// stacked. A snake activation's <c>alpha</c> is written as <c>exp(alpha)</c> and its <c>beta</c> as
/// <c>1 / (exp(beta) + 1e-9)</c>, so the engine's graph needs no exponential. And some types are forced by
/// name: the kernels the engine convolves with only in half or single precision are written so, and the code
/// predictor's last feed-forward weight is single precision because its input outgrows half precision.
/// </para>
/// <para>
/// THE ORDER is the engine converter's: the decoder's tensors first, then the reference encoder's, both in the
/// order that converter generates them, then the checkpoint's own tensors in name order, each stack written where
/// its last member falls.
/// </para>
/// </remarks>
internal static class Qwen3TtsProjector
{
    /// <summary>The architecture name the projector is written as.</summary>
    internal const string ArchitectureName = "clip";

    /// <summary>How many codebooks the code predictor and the acoustic quantizer stack.</summary>
    internal const int StackedCodebooks = 15;

    /// <summary>The ECAPA speaker encoder's block count, which the engine's converter fixes at four.</summary>
    private const int SpeakerEncoderBlocks = 4;

    private const string CodePredictorPrefix = "talker.code_predictor.";
    private const string CodecEmbedding = "talker.model.codec_embedding.weight";

    private static readonly Dictionary<string, string> CodeLayerNames = new Dictionary<string, string>(StringComparer.Ordinal)
    {
        ["input_layernorm"] = "ln1",
        ["self_attn.q_proj"] = "attn_q",
        ["self_attn.q_norm"] = "attn_q_norm",
        ["self_attn.k_proj"] = "attn_k",
        ["self_attn.k_norm"] = "attn_k_norm",
        ["self_attn.v_proj"] = "attn_v",
        ["self_attn.o_proj"] = "attn_out",
        ["post_attention_layernorm"] = "ln2",
        ["mlp.gate_proj"] = "ffn_gate",
        ["mlp.up_proj"] = "ffn_up",
        ["mlp.down_proj"] = "ffn_down",
    };

    /// <summary>The checkpoint tensors the projector reads, in the order the engine's converter reads them.</summary>
    /// <param name="weights">The checkpoint's tensors, in name order.</param>
    /// <returns>The speaker encoder's, the code predictor's, and the talker's codec embedding.</returns>
    internal static List<CheckpointTensor> SelectTensors(IReadOnlyList<CheckpointTensor> weights)
    {
        var selected = new List<CheckpointTensor>();
        foreach (CheckpointTensor tensor in weights)
        {
            if (tensor.Name.StartsWith("speaker_encoder.", StringComparison.Ordinal)
                || tensor.Name.StartsWith(CodePredictorPrefix, StringComparison.Ordinal)
                || string.Equals(tensor.Name, CodecEmbedding, StringComparison.Ordinal))
            {
                selected.Add(tensor);
            }
        }

        return selected;
    }

    /// <summary>The type the engine's Qwen3-TTS converter forces for a projector tensor, or <see langword="null"/>.</summary>
    /// <param name="name">The tensor's GGUF name.</param>
    /// <param name="dimensions">How many dimensions it has.</param>
    /// <returns>The forced type.</returns>
    internal static GgufTensorType? ForcedType(string name, int dimensions)
    {
        // The engine's one-dimensional convolutions have no bfloat16 kernel.
        if (name.EndsWith(".weight", StringComparison.Ordinal)
            && (name == "a.gen.wav.pre_conv.weight" || name == "a.gen.wav.dac.entry.weight"
                || name == "a.gen.wav.dac.post_conv.weight"
                || (name.Contains(".up.blk.", StringComparison.Ordinal)
                    && name.EndsWith(".dwconv.weight", StringComparison.Ordinal))
                || (name.Contains(".dac.blk.", StringComparison.Ordinal)
                    && (name.EndsWith(".conv1.weight", StringComparison.Ordinal)
                        || name.EndsWith(".conv2.weight", StringComparison.Ordinal)))))
        {
            return GgufTensorType.F16;
        }

        // The reference encoder's convolutions run in single precision.
        if (name.StartsWith("a.seanet.", StringComparison.Ordinal) || name == "a.downsample.conv.weight")
        {
            return GgufTensorType.F32;
        }

        // Codes are picked by the nearest codebook entry, which a coarser type changes.
        if (name.StartsWith("a.gen.enc.tfm.blk.", StringComparison.Ordinal)
            && name.EndsWith(".weight", StringComparison.Ordinal) && dimensions == 2)
        {
            return GgufTensorType.F16;
        }

        if (name.StartsWith("a.gen.enc.quant.", StringComparison.Ordinal))
        {
            return GgufTensorType.F32;
        }

        // Transposed-convolution kernels: only half and single precision are implemented, and these are single.
        if (name.EndsWith(".conv.weight", StringComparison.Ordinal)
            && (name.Contains(".up.blk.", StringComparison.Ordinal) || name.Contains(".dac.blk.", StringComparison.Ordinal)))
        {
            return GgufTensorType.F32;
        }

        // The code predictor's feed-forward intermediate peaks above the half-precision range.
        if (name.StartsWith("a.gen.code.blk.", StringComparison.Ordinal)
            && name.EndsWith(".ffn_down.weight", StringComparison.Ordinal))
        {
            return GgufTensorType.F32;
        }

        return null;
    }

    /// <summary>Plans the projector's tensors.</summary>
    /// <param name="config">The checkpoint's configuration.</param>
    /// <param name="weights">The checkpoint's own weights.</param>
    /// <param name="codec">The speech tokenizer's weights.</param>
    /// <param name="fileType">The file type.</param>
    /// <returns>The plan.</returns>
    /// <exception cref="CheckpointFormatException">A tensor cannot be placed, or one the file needs is missing.</exception>
    internal static Qwen3TtsTensorPlan Plan(Qwen3TtsConfig config, CheckpointWeights weights, CheckpointWeights codec,
        GgufFileType fileType)
    {
        var plan = new Qwen3TtsTensorPlan(fileType);
        var sources = new CodecSource(codec);
        PlanDecoder(plan, config, sources);
        if (config.HasSpeakerEncoder && config.EncoderStageCount > 0
            && sources.Contains("encoder.downsample.conv.weight"))
        {
            PlanReferenceEncoder(plan, config, sources);
        }

        PlanCheckpointTensors(plan, config, weights);
        return plan;
    }

    /// <summary>Writes the projector's own key-values, in the order the engine's converter writes them.</summary>
    /// <param name="writer">The file being built.</param>
    /// <param name="config">The checkpoint's configuration.</param>
    /// <param name="fileType">The file type.</param>
    internal static void WriteParameters(GgufWriter writer, Qwen3TtsConfig config, GgufFileType fileType)
    {
        writer.AddUInt32("general.file_type", (uint)fileType);
        if (config.HasSpeakerEncoder)
        {
            writer.AddBoolean("clip.has_audio_encoder", true);
            writer.AddString("clip.audio.projector_type", "qwen3tts_spkenc");
            writer.AddUInt32("clip.audio.projection_dim", (uint)config.TalkerHiddenSize);

            // The mel front end the speaker encoder reads, and the dimensions the engine's loader asks for of
            // every audio encoder; the ECAPA network has no attention, so those are placeholders, as upstream.
            writer.AddUInt32("clip.audio.num_mel_bins", 128);
            writer.AddUInt32("clip.audio.block_count", 3);
            writer.AddUInt32("clip.audio.embedding_length", 1536);
            writer.AddUInt32("clip.audio.attention.head_count", 1);
            writer.AddUInt32("clip.audio.feed_forward_length", 1536);
            writer.AddFloat32("clip.audio.attention.layer_norm_epsilon", 1e-5f);
        }
        else
        {
            // A generation-only projector: the loader reads this flag as optional, false by default, and says it
            // here so that the file states there is no speaker encoder rather than leaving it to be inferred.
            writer.AddBoolean("clip.has_audio_encoder", false);
        }

        writer.AddBoolean("clip.has_gen_audio_encoder", true);
        writer.AddString("clip.gen.audio.projector_type", "qwen3tts_gen");
        writer.AddUInt32("clip.gen.audio.projection_dim", (uint)config.TalkerHiddenSize);
        writer.AddUInt32("clip.gen.audio.embedding_length", (uint)config.CodePredictorHiddenSize);
        writer.AddUInt32("clip.gen.audio.feed_forward_length", (uint)config.CodePredictorFeedForwardSize);
        writer.AddUInt32("clip.gen.audio.block_count", (uint)config.CodePredictorBlockCount);
        writer.AddUInt32("clip.gen.audio.attention.head_count", (uint)config.CodePredictorHeadCount);
        writer.AddUInt32("clip.gen.audio.attention.head_count_kv", (uint)config.CodePredictorHeadCountKv);
        writer.AddFloat32("clip.gen.audio.attention.layer_norm_epsilon", (float)config.CodePredictorNormEpsilon);
    }

    /// <summary>The speech tokenizer's decoder: quantizer, pre-convolution, transformer, upsampler and DAC decoder.</summary>
    private static void PlanDecoder(Qwen3TtsTensorPlan plan, Qwen3TtsConfig config, CodecSource source)
    {
        const string q = "decoder.quantizer.";
        AddSqueezed(plan, "a.gen.wav.quant.first.in_proj.weight", source, q + "rvq_first.input_proj.weight");
        AddSqueezed(plan, "a.gen.wav.quant.first.out_proj.weight", source, q + "rvq_first.output_proj.weight");
        AddCodebooks(plan, "a.gen.wav.quant.first.codebook.weight", source, q + "rvq_first.vq.layers.",
            "._codebook.embedding_sum", "._codebook.cluster_usage", 1);
        AddSqueezed(plan, "a.gen.wav.quant.rest.in_proj.weight", source, q + "rvq_rest.input_proj.weight");
        AddSqueezed(plan, "a.gen.wav.quant.rest.out_proj.weight", source, q + "rvq_rest.output_proj.weight");
        AddCodebooks(plan, "a.gen.wav.quant.rest.codebook.weight", source, q + "rvq_rest.vq.layers.",
            "._codebook.embedding_sum", "._codebook.cluster_usage", StackedCodebooks);

        AddCopy(plan, "a.gen.wav.pre_conv.weight", source, "decoder.pre_conv.conv.weight");
        AddCopy(plan, "a.gen.wav.pre_conv.bias", source, "decoder.pre_conv.conv.bias");

        const string t = "decoder.pre_transformer.";
        AddCopy(plan, "a.gen.wav.tfm.in_proj.weight", source, t + "input_proj.weight");
        AddCopy(plan, "a.gen.wav.tfm.in_proj.bias", source, t + "input_proj.bias");
        AddCopy(plan, "a.gen.wav.tfm.out_proj.weight", source, t + "output_proj.weight");
        AddCopy(plan, "a.gen.wav.tfm.out_proj.bias", source, t + "output_proj.bias");
        AddCopy(plan, "a.gen.wav.tfm.output_norm.weight", source, t + "norm.weight");
        string[,] layer =
        {
            { "input_layernorm.weight", "ln1.weight" },
            { "self_attn.q_proj.weight", "attn_q.weight" },
            { "self_attn.k_proj.weight", "attn_k.weight" },
            { "self_attn.v_proj.weight", "attn_v.weight" },
            { "self_attn.o_proj.weight", "attn_out.weight" },
            { "self_attn_layer_scale.scale", "ls1.weight" },
            { "post_attention_layernorm.weight", "ln2.weight" },
            { "mlp.gate_proj.weight", "ffn_gate.weight" },
            { "mlp.up_proj.weight", "ffn_up.weight" },
            { "mlp.down_proj.weight", "ffn_down.weight" },
            { "mlp_layer_scale.scale", "ls2.weight" },
        };
        for (int block = 0; block < config.DecoderLayerCount; block++)
        {
            string b = block.ToString(CultureInfo.InvariantCulture);
            for (int i = 0; i < layer.GetLength(0); i++)
            {
                AddCopy(plan, "a.gen.wav.tfm.blk." + b + "." + layer[i, 1], source,
                    t + "layers." + b + "." + layer[i, 0]);
            }
        }

        string[,] upsample =
        {
            { "0.conv.weight", "conv.weight" },
            { "0.conv.bias", "conv.bias" },
            { "1.dwconv.conv.weight", "dwconv.weight" },
            { "1.dwconv.conv.bias", "dwconv.bias" },
            { "1.norm.weight", "norm.weight" },
            { "1.norm.bias", "norm.bias" },
            { "1.pwconv1.weight", "pw1.weight" },
            { "1.pwconv1.bias", "pw1.bias" },
            { "1.pwconv2.weight", "pw2.weight" },
            { "1.pwconv2.bias", "pw2.bias" },
            { "1.gamma", "gamma" },
        };
        for (int block = 0; block < config.DecoderUpsampleBlockCount; block++)
        {
            string b = block.ToString(CultureInfo.InvariantCulture);
            for (int i = 0; i < upsample.GetLength(0); i++)
            {
                AddCopy(plan, "a.gen.wav.up.blk." + b + "." + upsample[i, 1], source,
                    "decoder.upsample." + b + "." + upsample[i, 0]);
            }
        }

        AddCopy(plan, "a.gen.wav.dac.entry.weight", source, "decoder.decoder.0.conv.weight");
        AddCopy(plan, "a.gen.wav.dac.entry.bias", source, "decoder.decoder.0.conv.bias");
        for (int block = 0; block < config.DecoderDacBlockCount; block++)
        {
            string b = block.ToString(CultureInfo.InvariantCulture);
            string d = "decoder.decoder." + (block + 1).ToString(CultureInfo.InvariantCulture) + ".block.";
            AddSnake(plan, "a.gen.wav.dac.blk." + b + ".snake", source, d + "0.alpha", d + "0.beta");
            AddCopy(plan, "a.gen.wav.dac.blk." + b + ".conv.weight", source, d + "1.conv.weight");
            AddCopy(plan, "a.gen.wav.dac.blk." + b + ".conv.bias", source, d + "1.conv.bias");
            for (int unit = 0; unit < 3; unit++)
            {
                string r = "a.gen.wav.dac.blk." + b + ".res." + unit.ToString(CultureInfo.InvariantCulture) + ".";
                string u = d + (unit + 2).ToString(CultureInfo.InvariantCulture) + ".";
                AddSnake(plan, r + "act1", source, u + "act1.alpha", u + "act1.beta");
                AddCopy(plan, r + "conv1.weight", source, u + "conv1.conv.weight");
                AddCopy(plan, r + "conv1.bias", source, u + "conv1.conv.bias");
                AddSnake(plan, r + "act2", source, u + "act2.alpha", u + "act2.beta");
                AddCopy(plan, r + "conv2.weight", source, u + "conv2.conv.weight");
                AddCopy(plan, r + "conv2.bias", source, u + "conv2.conv.bias");
            }
        }

        string post = "decoder.decoder." + (config.DecoderDacBlockCount + 1).ToString(CultureInfo.InvariantCulture);
        string output = "decoder.decoder." + (config.DecoderDacBlockCount + 2).ToString(CultureInfo.InvariantCulture);
        AddSnake(plan, "a.gen.wav.dac.post_snake", source, post + ".alpha", post + ".beta");
        AddCopy(plan, "a.gen.wav.dac.post_conv.weight", source, output + ".conv.weight");
        AddCopy(plan, "a.gen.wav.dac.post_conv.bias", source, output + ".conv.bias");
    }

    /// <summary>
    /// The speech tokenizer's encoder - SEANet convolutions, a downsampling convolution, a transformer and the
    /// quantizer's input side - which turns a reference clip into codes for voice cloning.
    /// </summary>
    private static void PlanReferenceEncoder(Qwen3TtsTensorPlan plan, Qwen3TtsConfig config, CodecSource source)
    {
        int stages = config.EncoderStageCount;
        string Seanet(int index, string suffix) =>
            "encoder.encoder.layers." + index.ToString(CultureInfo.InvariantCulture) + "." + suffix;

        foreach (string suffix in new[] { "weight", "bias" })
        {
            AddCopy(plan, "a.seanet.conv_in." + suffix, source, Seanet(0, "conv." + suffix));
            AddCopy(plan, "a.seanet.conv_out." + suffix, source, Seanet(3 * stages + 2, "conv." + suffix));
            for (int stage = 0; stage < stages; stage++)
            {
                string s = "a.seanet.blk." + stage.ToString(CultureInfo.InvariantCulture) + ".";
                AddCopy(plan, s + "res_conv1." + suffix, source, Seanet(3 * stage + 1, "block.1.conv." + suffix));
                AddCopy(plan, s + "res_conv2." + suffix, source, Seanet(3 * stage + 1, "block.3.conv." + suffix));
                AddCopy(plan, s + "scale_conv." + suffix, source, Seanet(3 * stage + 3, "conv." + suffix));
            }
        }

        AddCopy(plan, "a.downsample.conv.weight", source, "encoder.downsample.conv.weight");

        string[,] layer =
        {
            { "input_layernorm.weight", "ln1.weight" },
            { "input_layernorm.bias", "ln1.bias" },
            { "self_attn.q_proj.weight", "attn_q.weight" },
            { "self_attn.k_proj.weight", "attn_k.weight" },
            { "self_attn.v_proj.weight", "attn_v.weight" },
            { "self_attn.o_proj.weight", "attn_out.weight" },
            { "self_attn_layer_scale.scale", "ls1.weight" },
            { "post_attention_layernorm.weight", "ln2.weight" },
            { "post_attention_layernorm.bias", "ln2.bias" },
            { "mlp.fc1.weight", "ffn_up.weight" },
            { "mlp.fc2.weight", "ffn_down.weight" },
            { "mlp_layer_scale.scale", "ls2.weight" },
        };
        for (int block = 0; block < config.EncoderLayerCount; block++)
        {
            string b = block.ToString(CultureInfo.InvariantCulture);
            for (int i = 0; i < layer.GetLength(0); i++)
            {
                AddCopy(plan, "a.gen.enc.tfm.blk." + b + "." + layer[i, 1], source,
                    "encoder.encoder_transformer.layers." + b + "." + layer[i, 0]);
            }
        }

        const string semantic = "encoder.quantizer.semantic_residual_vector_quantizer";
        const string acoustic = "encoder.quantizer.acoustic_residual_vector_quantizer";
        AddSqueezed(plan, "a.gen.enc.quant.first.in_proj.weight", source, semantic + ".input_proj.weight");
        AddCodebooks(plan, "a.gen.enc.quant.first.codebook.weight", source, semantic + ".layers.",
            ".codebook.embed_sum", ".codebook.cluster_usage", 1);
        AddSqueezed(plan, "a.gen.enc.quant.rest.in_proj.weight", source, acoustic + ".input_proj.weight");
        AddCodebooks(plan, "a.gen.enc.quant.rest.codebook.weight", source, acoustic + ".layers.",
            ".codebook.embed_sum", ".codebook.cluster_usage", StackedCodebooks);
    }

    /// <summary>The checkpoint's own tensors: speaker encoder, code predictor and the talker's codec embedding.</summary>
    private static void PlanCheckpointTensors(Qwen3TtsTensorPlan plan, Qwen3TtsConfig config, CheckpointWeights weights)
    {
        var embeddings = new Dictionary<int, CheckpointTensor>();
        var heads = new Dictionary<int, CheckpointTensor>();
        Dictionary<string, string> speakerNames = BuildSpeakerEncoderNames();
        foreach (CheckpointTensor tensor in SelectTensors(weights.Tensors))
        {
            string name = tensor.Name;
            if (name.EndsWith(".attention.masked_bias", StringComparison.Ordinal)
                || name.EndsWith(".attention.bias", StringComparison.Ordinal)
                || name.EndsWith(".rotary_emb.inv_freq", StringComparison.Ordinal))
            {
                continue;
            }

            if (string.Equals(name, CodecEmbedding, StringComparison.Ordinal))
            {
                AddCopy(plan, "a.gen.code.out_embd.weight", weights, tensor);
                continue;
            }

            if (string.Equals(name, CodePredictorPrefix + "model.norm.weight", StringComparison.Ordinal))
            {
                AddCopy(plan, "a.gen.code.output_norm.weight", weights, tensor);
                continue;
            }

            if (name.StartsWith(CodePredictorPrefix + "small_to_mtp_projection.", StringComparison.Ordinal))
            {
                AddCopy(plan, "a.gen.code.proj_in." + name.Substring(name.LastIndexOf('.') + 1), weights, tensor);
                continue;
            }

            if (TryCollect(name, CodePredictorPrefix + "model.codec_embedding.", tensor, embeddings))
            {
                if (embeddings.Count == StackedCodebooks)
                {
                    AddStack(plan, "a.gen.code.embd.weight", weights, embeddings);
                }

                continue;
            }

            if (TryCollect(name, CodePredictorPrefix + "lm_head.", tensor, heads))
            {
                if (heads.Count == StackedCodebooks)
                {
                    AddStack(plan, "a.gen.code.head.weight", weights, heads);
                }

                continue;
            }

            if (TryMapCodeLayer(name, out string layerName))
            {
                AddCopy(plan, layerName, weights, tensor);
                continue;
            }

            if (TryMapSpeakerEncoder(name, speakerNames, out string speakerName))
            {
                AddCopy(plan, speakerName, weights, tensor);
                continue;
            }

            throw new CheckpointFormatException("The Qwen3-TTS checkpoint holds the tensor \"" + name + "\", which " +
                "has no place in the projector.");
        }

        if (embeddings.Count != StackedCodebooks || heads.Count != StackedCodebooks)
        {
            throw new CheckpointFormatException("The Qwen3-TTS checkpoint's code predictor has " +
                embeddings.Count.ToString(CultureInfo.InvariantCulture) + " codec embeddings and " +
                heads.Count.ToString(CultureInfo.InvariantCulture) + " heads; the projector stacks " +
                StackedCodebooks.ToString(CultureInfo.InvariantCulture) + " of each.");
        }
    }

    private static bool TryCollect(string name, string prefix, CheckpointTensor tensor,
        Dictionary<int, CheckpointTensor> collected)
    {
        if (!name.StartsWith(prefix, StringComparison.Ordinal))
        {
            return false;
        }

        string rest = name.Substring(prefix.Length);
        int dot = rest.IndexOf('.');
        if (dot <= 0 || !int.TryParse(rest.Substring(0, dot), NumberStyles.None, CultureInfo.InvariantCulture,
                out int index) || index >= StackedCodebooks)
        {
            throw new CheckpointFormatException("The Qwen3-TTS tensor \"" + name + "\" is not one of the " +
                StackedCodebooks.ToString(CultureInfo.InvariantCulture) + " the projector stacks.");
        }

        collected[index] = tensor;
        return true;
    }

    private static bool TryMapCodeLayer(string name, out string mapped)
    {
        const string prefix = CodePredictorPrefix + "model.layers.";
        mapped = null;
        if (!name.StartsWith(prefix, StringComparison.Ordinal))
        {
            return false;
        }

        string rest = name.Substring(prefix.Length);
        int dot = rest.IndexOf('.');
        int last = rest.LastIndexOf('.');
        if (dot <= 0 || last <= dot
            || !int.TryParse(rest.Substring(0, dot), NumberStyles.None, CultureInfo.InvariantCulture, out int block)
            || !CodeLayerNames.TryGetValue(rest.Substring(dot + 1, last - dot - 1), out string key))
        {
            return false;
        }

        // The engine's converter names every one of these ".weight", whatever the source's suffix.
        mapped = "a.gen.code.blk." + block.ToString(CultureInfo.InvariantCulture) + "." + key + ".weight";
        return true;
    }

    private static bool TryMapSpeakerEncoder(string name, Dictionary<string, string> names, out string mapped)
    {
        mapped = null;
        const string res2 = "res2net_block.blocks.";
        int res2At = name.IndexOf(res2, StringComparison.Ordinal);
        if (name.StartsWith("speaker_encoder.", StringComparison.Ordinal) && res2At >= 0)
        {
            int block = FirstNumber(name);
            string rest = name.Substring(res2At + res2.Length);
            int dot = rest.IndexOf('.');
            if (block >= 0 && dot > 0 && int.TryParse(rest.Substring(0, dot), NumberStyles.None,
                    CultureInfo.InvariantCulture, out int unit))
            {
                mapped = "a.blk." + block.ToString(CultureInfo.InvariantCulture) + ".res2." +
                    unit.ToString(CultureInfo.InvariantCulture) + name.Substring(name.LastIndexOf('.'));
                return true;
            }

            return false;
        }

        if (names.TryGetValue(name, out mapped))
        {
            return true;
        }

        foreach (string suffix in new[] { ".weight", ".bias" })
        {
            if (name.EndsWith(suffix, StringComparison.Ordinal)
                && names.TryGetValue(name.Substring(0, name.Length - suffix.Length), out string stem))
            {
                mapped = stem + suffix;
                return true;
            }
        }

        return false;
    }

    /// <summary>The engine's names for the ECAPA speaker encoder's modules, for its four blocks.</summary>
    private static Dictionary<string, string> BuildSpeakerEncoderNames()
    {
        var names = new Dictionary<string, string>(StringComparer.Ordinal)
        {
            ["speaker_encoder.mfa.conv"] = "a.conv_out",
            ["speaker_encoder.fc"] = "mm.a.fc",
            ["speaker_encoder.asp.conv"] = "a.asp_attn",
            ["speaker_encoder.asp.tdnn.conv"] = "a.asp_tdnn",
        };
        for (int block = 0; block < SpeakerEncoderBlocks; block++)
        {
            string b = block.ToString(CultureInfo.InvariantCulture);
            names["speaker_encoder.blocks." + b + ".conv"] = "a.conv1d." + b;
            names["speaker_encoder.blocks." + b + ".tdnn1.conv"] = "a.blk." + b + ".conv_pw1";
            names["speaker_encoder.blocks." + b + ".tdnn2.conv"] = "a.blk." + b + ".conv_pw2";
            names["speaker_encoder.blocks." + b + ".se_block.conv1"] = "a.blk." + b + ".se_conv1";
            names["speaker_encoder.blocks." + b + ".se_block.conv2"] = "a.blk." + b + ".se_conv2";
        }

        return names;
    }

    /// <summary>The first dot-separated part of a name that is a number, as the engine takes a block index.</summary>
    private static int FirstNumber(string name)
    {
        foreach (string part in name.Split('.'))
        {
            if (part.Length > 0 && int.TryParse(part, NumberStyles.None, CultureInfo.InvariantCulture, out int value))
            {
                return value;
            }
        }

        return -1;
    }

    private static void AddCopy(Qwen3TtsTensorPlan plan, string name, CheckpointWeights weights, CheckpointTensor tensor)
    {
        plan.AddCopy(name, weights, tensor, null, ForcedType(name, tensor.Shape.Count));
    }

    private static void AddCopy(Qwen3TtsTensorPlan plan, string name, CodecSource source, string sourceName)
    {
        CheckpointTensor tensor = source.Require(sourceName);
        plan.AddCopy(name, source.Weights, tensor, null, ForcedType(name, tensor.Shape.Count));
    }

    private static void AddSqueezed(Qwen3TtsTensorPlan plan, string name, CodecSource source, string sourceName)
    {
        CheckpointTensor tensor = source.Require(sourceName);
        IReadOnlyList<long> shape = Qwen3TtsTensorPlan.SqueezeLast(tensor.Shape);
        plan.AddCopy(name, source.Weights, tensor, shape, ForcedType(name, shape.Count));
    }

    private static void AddStack(Qwen3TtsTensorPlan plan, string name, CheckpointWeights weights,
        Dictionary<int, CheckpointTensor> collected)
    {
        var ordered = new List<CheckpointTensor>(StackedCodebooks);
        for (int i = 0; i < StackedCodebooks; i++)
        {
            ordered.Add(collected[i]);
        }

        plan.AddStack(name, weights, ordered, ForcedType(name, ordered[0].Shape.Count + 1));
    }

    /// <summary>
    /// A codebook - or a stack of them - folded from the quantizer's running statistics:
    /// <c>embedding_sum[i] / max(cluster_usage[i], 1e-5)</c> for every entry <c>i</c>.
    /// </summary>
    private static void AddCodebooks(Qwen3TtsTensorPlan plan, string name, CodecSource source, string prefix,
        string sumSuffix, string usageSuffix, int count)
    {
        var sums = new List<CheckpointTensor>(count);
        var usages = new List<CheckpointTensor>(count);
        for (int i = 0; i < count; i++)
        {
            string layer = prefix + i.ToString(CultureInfo.InvariantCulture);
            CheckpointTensor sum = source.Require(layer + sumSuffix);
            CheckpointTensor usage = source.Require(layer + usageSuffix);
            if (sum.Shape.Count != 2 || usage.Shape.Count != 1 || usage.Shape[0] != sum.Shape[0])
            {
                throw new CheckpointFormatException("The codebook \"" + sum.Name + "\" [" + string.Join(", ", sum.Shape) +
                    "] does not match its usage counts \"" + usage.Name + "\" [" + string.Join(", ", usage.Shape) + "].");
            }

            sums.Add(sum);
            usages.Add(usage);
        }

        var shape = new List<long>();
        if (count > 1)
        {
            shape.Add(count);
        }

        shape.AddRange(sums[0].Shape);
        CheckpointWeights weights = source.Weights;
        plan.AddComputed(name, shape, ForcedType(name, shape.Count), async cancellationToken =>
        {
            long entries = sums[0].ElementCount;
            var values = new float[entries * count];
            for (int i = 0; i < count; i++)
            {
                float[] sum = await Qwen3TtsTensorPlan.ReadAllAsync(weights, sums[i], cancellationToken)
                    .ConfigureAwait(false);
                float[] usage = await Qwen3TtsTensorPlan.ReadAllAsync(weights, usages[i], cancellationToken)
                    .ConfigureAwait(false);
                FoldCodebook(sum, usage, values, i * entries);
            }

            return values;
        });
    }

    /// <summary>Folds one codebook into a destination: each row divided by its clamped usage count.</summary>
    /// <param name="sum">The running sums, <c>[entries, width]</c>.</param>
    /// <param name="usage">The usage counts, <c>[entries]</c>.</param>
    /// <param name="destination">Receives the codebook.</param>
    /// <param name="offset">Where in the destination it starts.</param>
    internal static void FoldCodebook(float[] sum, float[] usage, float[] destination, long offset)
    {
        int width = sum.Length / usage.Length;
        for (int entry = 0; entry < usage.Length; entry++)
        {
            float divisor = MathF.Max(usage[entry], 1e-5f);
            for (int j = 0; j < width; j++)
            {
                destination[offset + (long)entry * width + j] = sum[entry * width + j] / divisor;
            }
        }
    }

    /// <summary>A snake activation's two parameters, folded: <c>exp(alpha)</c> and <c>1 / (exp(beta) + 1e-9)</c>.</summary>
    private static void AddSnake(Qwen3TtsTensorPlan plan, string name, CodecSource source, string alphaName,
        string betaName)
    {
        CheckpointTensor alpha = source.Require(alphaName);
        CheckpointTensor beta = source.Require(betaName);
        CheckpointWeights weights = source.Weights;
        plan.AddComputed(name + ".alpha", alpha.Shape, ForcedType(name + ".alpha", alpha.Shape.Count),
            async cancellationToken =>
            {
                float[] values = await Qwen3TtsTensorPlan.ReadAllAsync(weights, alpha, cancellationToken)
                    .ConfigureAwait(false);
                FoldSnakeAlpha(values);
                return values;
            });
        plan.AddComputed(name + ".beta", beta.Shape, ForcedType(name + ".beta", beta.Shape.Count),
            async cancellationToken =>
            {
                float[] values = await Qwen3TtsTensorPlan.ReadAllAsync(weights, beta, cancellationToken)
                    .ConfigureAwait(false);
                FoldSnakeBeta(values);
                return values;
            });
    }

    /// <summary>
    /// Replaces each value by its exponential, in single precision, with the exponential the engine converter's
    /// tensor library computes (<see cref="TorchSingleExp"/>).
    /// </summary>
    /// <param name="values">The values.</param>
    internal static void FoldSnakeAlpha(float[] values)
    {
        for (int i = 0; i < values.Length; i++)
        {
            values[i] = TorchSingleExp.Exp(values[i]);
        }
    }

    /// <summary>
    /// Replaces each value <c>b</c> by <c>1 / (exp(b) + 1e-9)</c>, in single precision - the sum rounded, then
    /// the reciprocal - with the exponential the engine converter's tensor library computes.
    /// </summary>
    /// <param name="values">The values.</param>
    internal static void FoldSnakeBeta(float[] values)
    {
        for (int i = 0; i < values.Length; i++)
        {
            float divisor = TorchSingleExp.Exp(values[i]) + 1e-9f;
            values[i] = 1f / divisor;
        }
    }

    /// <summary>The speech tokenizer's weights, looked up by name.</summary>
    private sealed class CodecSource
    {
        private readonly Dictionary<string, CheckpointTensor> _byName =
            new Dictionary<string, CheckpointTensor>(StringComparer.Ordinal);

        internal CodecSource(CheckpointWeights weights)
        {
            Weights = weights;
            foreach (CheckpointTensor tensor in weights.Tensors)
            {
                _byName[tensor.Name] = tensor;
            }
        }

        internal CheckpointWeights Weights { get; }

        internal bool Contains(string name)
        {
            return _byName.ContainsKey(name);
        }

        internal CheckpointTensor Require(string name)
        {
            if (_byName.TryGetValue(name, out CheckpointTensor tensor))
            {
                return tensor;
            }

            throw new CheckpointFormatException("The Qwen3-TTS speech tokenizer has no tensor \"" + name + "\", " +
                "which the projector's audio decoder needs.");
        }
    }
}
