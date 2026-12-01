using System;
using System.Collections.Generic;
using System.Globalization;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;

namespace CodeBrix.Ollama.ModelManager; //was previously: conversion/qwen3tts.py@b12891, conversion/base.py@b12891;

/// <summary>
/// The first of Qwen3-TTS's two GGUF files: the talker, written as the <c>qwen3tts</c> architecture the
/// engine's own library runs - a Qwen3 decoder whose vocabulary is the text vocabulary followed by the codec's.
/// </summary>
/// <remarks>
/// <para>
/// THREE THINGS ARE NOT COPIED AS THEY STAND. The text projection - two linear layers between the text embedding
/// and the talker - is folded into the text embedding table, because it is applied to every text row the model
/// looks up and to nothing else. The codec embedding is appended to that table, so that a codec code <c>c</c> is
/// token <c>text_vocab_size + c</c>, and the vocabulary is extended to match with one CONTROL token per codec row.
/// And the output head is the codec head, smaller than the vocabulary: the engine pads its logits for the text
/// rows. Everything else is the Qwen3 layout under the engine's usual names, with no rotary permutation - the
/// talker's rotary embedding is the interleaved multi-section one, which the engine applies to the weights as
/// they are.
/// </para>
/// <para>
/// THE ORDER of the tensors is the engine converter's: it reads the checkpoint in name order and writes each
/// tensor as it goes, holding back the pieces of the folded table until the last of them has been read - so the
/// table is written where its last piece falls, which for the published checkpoints is the very end.
/// </para>
/// </remarks>
internal static class Qwen3TtsBackbone
{
    /// <summary>The architecture name the backbone is written as.</summary>
    internal const string ArchitectureName = "qwen3tts";

    private const string Prefix = "talker.";
    private const string CodePredictorPrefix = "talker.code_predictor.";
    private const string LayerPrefix = "model.layers.";
    private const string TextEmbedding = "model.text_embedding.weight";
    private const string CodecEmbedding = "model.codec_embedding.weight";
    private const string Fc1Weight = "text_projection.linear_fc1.weight";
    private const string Fc1Bias = "text_projection.linear_fc1.bias";
    private const string Fc2Weight = "text_projection.linear_fc2.weight";
    private const string Fc2Bias = "text_projection.linear_fc2.bias";

    /// <summary>How many logits at the end of the vocabulary the suppression covers, as the engine's converter has it.</summary>
    private const long SuppressedTail = 1024;

    private static readonly string[] TextProjectionKeys = { TextEmbedding, Fc1Weight, Fc1Bias, Fc2Weight, Fc2Bias };

    /// <summary>The Qwen3 layer tensors, by their name inside a layer, and the engine's name for each.</summary>
    private static readonly Dictionary<string, string> LayerNames = new Dictionary<string, string>(StringComparer.Ordinal)
    {
        ["input_layernorm"] = "attn_norm",
        ["self_attn.q_proj"] = "attn_q",
        ["self_attn.k_proj"] = "attn_k",
        ["self_attn.v_proj"] = "attn_v",
        ["self_attn.o_proj"] = "attn_output",
        ["self_attn.q_norm"] = "attn_q_norm",
        ["self_attn.k_norm"] = "attn_k_norm",
        ["post_attention_layernorm"] = "ffn_norm",
        ["mlp.gate_proj"] = "ffn_gate",
        ["mlp.up_proj"] = "ffn_up",
        ["mlp.down_proj"] = "ffn_down",
    };

    /// <summary>The checkpoint tensors the backbone reads, in the order the engine's converter reads them.</summary>
    /// <param name="weights">The checkpoint's tensors, in name order.</param>
    /// <returns>Every <c>talker.*</c> tensor that is not the code predictor's.</returns>
    internal static List<CheckpointTensor> SelectTensors(IReadOnlyList<CheckpointTensor> weights)
    {
        var selected = new List<CheckpointTensor>();
        foreach (CheckpointTensor tensor in weights)
        {
            if (tensor.Name.StartsWith(Prefix, StringComparison.Ordinal)
                && !tensor.Name.StartsWith(CodePredictorPrefix, StringComparison.Ordinal))
            {
                selected.Add(tensor);
            }
        }

        return selected;
    }

    /// <summary>Plans the backbone's tensors.</summary>
    /// <param name="config">The checkpoint's configuration.</param>
    /// <param name="reader">The checkpoint.</param>
    /// <param name="fileType">The file type.</param>
    /// <returns>The plan.</returns>
    /// <exception cref="CheckpointFormatException">A tensor cannot be placed, or one the file needs is missing.</exception>
    internal static Qwen3TtsTensorPlan Plan(Qwen3TtsConfig config, CheckpointWeights reader, GgufFileType fileType)
    {
        var plan = new Qwen3TtsTensorPlan(fileType);
        var held = new Dictionary<string, CheckpointTensor>(StringComparer.Ordinal);
        bool tableWritten = false;
        foreach (CheckpointTensor tensor in SelectTensors(reader.Tensors))
        {
            string name = tensor.Name.Substring(Prefix.Length);
            if (IsUnused(name))
            {
                continue;
            }

            if (string.Equals(name, CodecEmbedding, StringComparison.Ordinal)
                || Array.IndexOf(TextProjectionKeys, name) >= 0)
            {
                held[name] = tensor;
                if (!tableWritten && held.Count == TextProjectionKeys.Length + 1)
                {
                    AddTokenEmbedding(plan, config, reader, held);
                    tableWritten = true;
                }

                continue;
            }

            if (string.Equals(name, "codec_head.weight", StringComparison.Ordinal))
            {
                plan.AddCopy("output.weight", reader, tensor, null, null);
                continue;
            }

            plan.AddCopy(MapName(name, config.TalkerBlockCount, tensor.Name), reader, tensor, null, null);
        }

        if (!tableWritten)
        {
            var missing = new List<string>();
            foreach (string key in TextProjectionKeys)
            {
                if (!held.ContainsKey(key))
                {
                    missing.Add(Prefix + key);
                }
            }

            if (!held.ContainsKey(CodecEmbedding))
            {
                missing.Add(Prefix + CodecEmbedding);
            }

            throw new CheckpointFormatException("The Qwen3-TTS checkpoint has no " + string.Join(", ", missing) +
                ", so the backbone's token embedding table cannot be built.");
        }

        return plan;
    }

    /// <summary>Writes the backbone's architecture key-values, in the order the engine's converter writes them.</summary>
    /// <param name="writer">The file being built.</param>
    /// <param name="config">The checkpoint's configuration.</param>
    /// <param name="fileType">The file type.</param>
    /// <param name="path">The configuration file, for messages.</param>
    /// <exception cref="NotSupportedException">The configuration asks for something this version does not write.</exception>
    internal static void WriteParameters(GgufWriter writer, Qwen3TtsConfig config, GgufFileType fileType, string path)
    {
        const string arch = ArchitectureName;
        writer.AddUInt32(arch + ".block_count", (uint)config.TalkerBlockCount);
        AddInteger(writer, config, arch + ".context_length", path, "max_position_embeddings", "n_ctx",
            "n_positions", "max_length", "max_sequence_length", "model_max_length");
        AddInteger(writer, config, arch + ".embedding_length", path, "hidden_size", "n_embd", "dim");
        AddInteger(writer, config, arch + ".feed_forward_length", path, "prefix_dense_intermediate_size",
            "dense_intermediate_size", "intermediate_size", "n_inner", "hidden_dim");
        AddInteger(writer, config, arch + ".attention.head_count", path, "num_attention_heads", "n_head", "n_heads");
        AddInteger(writer, config, arch + ".attention.head_count_kv", path, "num_key_value_heads", "n_kv_heads");

        if (IsFalse(config, "is_causal") || IsTrue(config, "use_bidirectional_attention"))
        {
            writer.AddBoolean(arch + ".attention.causal", false);
        }

        JsonElement rope = ReadRopeParameters(config);
        RefuseUnsupported(config, rope, path);
        if (rope.ValueKind == JsonValueKind.Object && rope.TryGetProperty("mrope_section", out JsonElement sections)
            && sections.ValueKind == JsonValueKind.Array)
        {
            // Padded to four sections - time, height, width and one more - and cut to four.
            var values = new List<int>();
            foreach (JsonElement section in sections.EnumerateArray())
            {
                values.Add((int)Qwen3TtsConfig.RequireInteger(section, "rope_scaling.mrope_section", path));
            }

            while (values.Count < 4)
            {
                values.Add(0);
            }

            writer.AddArray(arch + ".rope.dimension_sections", GgufValueType.Int32, values.GetRange(0, 4).ToArray());
        }

        if (TryReadRopeTheta(config, rope, out double theta))
        {
            writer.AddFloat32(arch + ".rope.freq_base", (float)theta);
        }

        AddSingle(writer, config, arch + ".attention.layer_norm_rms_epsilon", path, "rms_norm_eps", "norm_eps");
        AddSingle(writer, config, arch + ".attention.layer_norm_epsilon", path, "layer_norm_eps",
            "layer_norm_epsilon", "norm_epsilon");

        if (config.TextParameters.TryGetValue("head_dim", out JsonElement headDimension)
            && headDimension.ValueKind != JsonValueKind.Null)
        {
            uint value = (uint)Qwen3TtsConfig.RequireInteger(headDimension, "head_dim", path);
            writer.AddUInt32(arch + ".attention.key_length", value);
            writer.AddUInt32(arch + ".attention.value_length", value);
        }

        writer.AddUInt32("general.file_type", (uint)fileType);

        // Only the semantic codes and the end of speech may be sampled: the last 1024 logits of the extended
        // vocabulary are suppressed, all but the end-of-speech one.
        long vocabularySize = config.TextVocabularySize + config.CodecVocabularySize;
        long endOfSpeech = config.TextVocabularySize + config.CodecEndOfSpeechId;
        var suppressed = new List<int>();
        for (long id = vocabularySize - SuppressedTail; id < vocabularySize; id++)
        {
            if (id != endOfSpeech)
            {
                suppressed.Add((int)id);
            }
        }

        writer.AddArray("tokenizer.ggml.suppress_tokens", GgufValueType.Int32, suppressed.ToArray());
        writer.AddUInt32("tokenizer.ggml.eos_token_id", (uint)endOfSpeech);
        writer.AddBoolean("tokenizer.ggml.add_eos_token", false);
    }

    /// <summary>
    /// Turns the text tokenizer's export into the backbone's: the codec tokens appended, all CONTROL, and the keys
    /// the engine's Qwen3-TTS converter does not write taken away.
    /// </summary>
    /// <param name="export">The text tokenizer, as the byte-level road read it.</param>
    /// <param name="config">The checkpoint's configuration.</param>
    /// <param name="tokenizerConfig">The parsed <c>tokenizer_config.json</c>, or <see langword="null"/>.</param>
    /// <exception cref="CheckpointFormatException">
    /// The tokenizer files name an end-of-sequence token of their own, which would be written twice.
    /// </exception>
    internal static void ExtendVocabulary(TokenizerExport export, Qwen3TtsConfig config,
        TokenizerConfig tokenizerConfig)
    {
        if (export.SpecialTokenIds.ContainsKey("eos") || export.AddSpecialTokens.ContainsKey("eos"))
        {
            throw new CheckpointFormatException("The Qwen3-TTS checkpoint's tokenizer files name an end-of-" +
                "sequence setting of their own, but the backbone's end of sequence is the codec's end-of-speech " +
                "token; the engine's converter stops at the same conflict.");
        }

        foreach (string name in config.CodecTokenNames)
        {
            export.Tokens.Add(name);
            export.TokenTypes.Add((int)GgufTokenType.Control);
        }

        // The engine's Qwen3-TTS converter writes neither a prefix-space flag nor a chat template - it removes
        // the template outright, so that a runner never offers chat - and its special-vocabulary step writes
        // the space clean-up flag.
        export.AddSpacePrefix = null;
        export.ChatTemplate = null;
        export.CleanSpaces = tokenizerConfig == null ? null : tokenizerConfig.CleanUpTokenizationSpaces;
    }

    /// <summary>The engine's name for a talker tensor, its <c>talker.</c> prefix already removed.</summary>
    /// <param name="name">The tensor's name without the prefix.</param>
    /// <param name="blockCount">The talker's layer count.</param>
    /// <param name="sourceName">The tensor's full name, for the message.</param>
    /// <returns>The GGUF name.</returns>
    internal static string MapName(string name, int blockCount, string sourceName)
    {
        if (string.Equals(name, "model.norm.weight", StringComparison.Ordinal))
        {
            return "output_norm.weight";
        }

        if (name.StartsWith(LayerPrefix, StringComparison.Ordinal))
        {
            string rest = name.Substring(LayerPrefix.Length);
            int dot = rest.IndexOf('.');
            string suffix = rest.EndsWith(".weight", StringComparison.Ordinal) ? ".weight"
                : rest.EndsWith(".bias", StringComparison.Ordinal) ? ".bias"
                : null;
            if (dot > 0 && suffix != null
                && int.TryParse(rest.Substring(0, dot), NumberStyles.None, CultureInfo.InvariantCulture, out int block)
                && block < blockCount)
            {
                string key = rest.Substring(dot + 1, rest.Length - dot - 1 - suffix.Length);
                if (LayerNames.TryGetValue(key, out string mapped))
                {
                    return "blk." + block.ToString(CultureInfo.InvariantCulture) + "." + mapped + suffix;
                }
            }
        }

        throw new CheckpointFormatException("The Qwen3-TTS checkpoint holds the tensor \"" + sourceName +
            "\", which has no place in the backbone.");
    }

    private static bool IsUnused(string name)
    {
        return name.EndsWith(".attention.masked_bias", StringComparison.Ordinal)
            || name.EndsWith(".attention.bias", StringComparison.Ordinal)
            || name.EndsWith(".rotary_emb.inv_freq", StringComparison.Ordinal);
    }

    private static void AddTokenEmbedding(Qwen3TtsTensorPlan plan, Qwen3TtsConfig config, CheckpointWeights reader,
        Dictionary<string, CheckpointTensor> held)
    {
        CheckpointTensor embedding = held[TextEmbedding];
        CheckpointTensor fc1 = held[Fc1Weight];
        CheckpointTensor fc1Bias = held[Fc1Bias];
        CheckpointTensor fc2 = held[Fc2Weight];
        CheckpointTensor fc2Bias = held[Fc2Bias];
        CheckpointTensor codec = held[CodecEmbedding];

        RequireShape(embedding, config.TextVocabularySize, -1);
        long textWidth = embedding.Shape[1];
        RequireShape(fc1, -1, textWidth);
        long hiddenWidth = fc1.Shape[0];
        RequireShape(fc1Bias, hiddenWidth);
        RequireShape(fc2, config.TalkerHiddenSize, hiddenWidth);
        RequireShape(fc2Bias, config.TalkerHiddenSize);
        RequireShape(codec, config.CodecVocabularySize, config.TalkerHiddenSize);

        string name = "token_embd.weight";
        long rows = config.TextVocabularySize + config.CodecVocabularySize;
        GgufTensorType type = Qwen3TtsTensorPlan.ChooseType(name, 2, null, plan.FileType);
        string activation = config.HiddenActivation;
        plan.Add(name, type, new[] { rows, config.TalkerHiddenSize }, async (destination, cancellationToken) =>
        {
            float[] w1 = Qwen3TtsTextProjectionFold.Pack(
                await Qwen3TtsTensorPlan.ReadAllAsync(reader, fc1, cancellationToken).ConfigureAwait(false),
                (int)hiddenWidth, (int)textWidth);
            float[] b1 = await Qwen3TtsTensorPlan.ReadAllAsync(reader, fc1Bias, cancellationToken).ConfigureAwait(false);
            float[] w2 = Qwen3TtsTextProjectionFold.Pack(
                await Qwen3TtsTensorPlan.ReadAllAsync(reader, fc2, cancellationToken).ConfigureAwait(false),
                (int)config.TalkerHiddenSize, (int)hiddenWidth);
            float[] b2 = await Qwen3TtsTensorPlan.ReadAllAsync(reader, fc2Bias, cancellationToken).ConfigureAwait(false);
            await Qwen3TtsTextProjectionFold.WriteAsync(destination, type, reader, embedding, w1, b1,
                (int)hiddenWidth, w2, b2, (int)config.TalkerHiddenSize, activation, codec, cancellationToken)
                .ConfigureAwait(false);
        });
    }

    private static void RequireShape(CheckpointTensor tensor, params long[] expected)
    {
        bool matches = tensor.Shape.Count == expected.Length;
        for (int i = 0; matches && i < expected.Length; i++)
        {
            matches = expected[i] < 0 ? tensor.Shape[i] > 0 : tensor.Shape[i] == expected[i];
        }

        if (!matches)
        {
            var described = new List<string>();
            foreach (long dimension in expected)
            {
                described.Add(dimension < 0 ? "*" : dimension.ToString(CultureInfo.InvariantCulture));
            }

            throw new CheckpointFormatException("The Qwen3-TTS tensor \"" + tensor.Name + "\" has the shape [" +
                string.Join(", ", tensor.Shape) + "] where [" + string.Join(", ", described) + "] is needed.");
        }
    }

    private static JsonElement ReadRopeParameters(Qwen3TtsConfig config)
    {
        if (config.TextParameters.TryGetValue("rope_parameters", out JsonElement parameters))
        {
            return parameters;
        }

        return config.TextParameters.TryGetValue("rope_scaling", out JsonElement scaling) ? scaling : default;
    }

    private static bool TryReadRopeTheta(Qwen3TtsConfig config, JsonElement rope, out double theta)
    {
        if (rope.ValueKind == JsonValueKind.Object && rope.TryGetProperty("rope_theta", out JsonElement inner)
            && inner.ValueKind == JsonValueKind.Number)
        {
            theta = inner.GetDouble();
            return true;
        }

        if (config.TryFindTextParameter(new[] { "global_rope_theta", "rope_global_theta", "rope_theta_global",
                "rope_theta", "rotary_emb_base" }, out JsonElement value) && value.ValueKind == JsonValueKind.Number)
        {
            theta = value.GetDouble();
            return true;
        }

        theta = 0;
        return false;
    }

    /// <summary>
    /// Refuses what the engine's converter would write keys for that the Qwen3-TTS backbone has never needed: a
    /// rotary scaling of any kind, sliding-window rotary bases, rotary-free layers and experts.
    /// </summary>
    private static void RefuseUnsupported(Qwen3TtsConfig config, JsonElement rope, string path)
    {
        if (rope.ValueKind == JsonValueKind.Object)
        {
            string type = rope.TryGetProperty("rope_type", out JsonElement ropeType)
                && ropeType.ValueKind == JsonValueKind.String
                    ? ropeType.GetString()
                    : rope.TryGetProperty("type", out JsonElement legacy) && legacy.ValueKind == JsonValueKind.String
                        ? legacy.GetString()
                        : null;
            if (type != null && !string.Equals(type, "default", StringComparison.Ordinal))
            {
                throw new NotSupportedException("The file \"" + path + "\" asks for the rotary scaling \"" + type +
                    "\", which this version does not write for a Qwen3-TTS backbone.");
            }

            if (rope.TryGetProperty("full_attention", out _) || rope.TryGetProperty("sliding_attention", out _))
            {
                throw new NotSupportedException("The file \"" + path + "\" gives separate rotary settings for " +
                    "full and sliding attention, which this version does not write for a Qwen3-TTS backbone.");
            }
        }

        string[] refused =
        {
            "local_rope_theta", "rope_local_theta", "rope_theta_local", "swa_rope_theta", "rope_local_base_freq",
            "no_rope_layers", "num_local_experts", "num_experts", "n_routed_experts", "num_experts_per_tok",
            "num_experts_per_token", "top_k_experts", "n_group", "topk_group"
        };
        foreach (string key in refused)
        {
            if (config.TextParameters.TryGetValue(key, out JsonElement value) && value.ValueKind != JsonValueKind.Null
                && !(value.ValueKind == JsonValueKind.Array && value.GetArrayLength() == 0))
            {
                throw new NotSupportedException("The file \"" + path + "\" sets " + key + ", which this version " +
                    "does not write for a Qwen3-TTS backbone.");
            }
        }
    }

    private static void AddInteger(GgufWriter writer, Qwen3TtsConfig config, string key, string path,
        params string[] names)
    {
        if (config.TryFindTextParameter(names, out JsonElement value))
        {
            writer.AddUInt32(key, (uint)Qwen3TtsConfig.RequireInteger(value, names[0], path));
        }
    }

    private static void AddSingle(GgufWriter writer, Qwen3TtsConfig config, string key, string path,
        params string[] names)
    {
        if (config.TryFindTextParameter(names, out JsonElement value))
        {
            writer.AddFloat32(key, (float)Qwen3TtsConfig.RequireNumber(value, names[0], path));
        }
    }

    private static bool IsFalse(Qwen3TtsConfig config, string key)
    {
        return config.TextParameters.TryGetValue(key, out JsonElement value) && value.ValueKind == JsonValueKind.False;
    }

    private static bool IsTrue(Qwen3TtsConfig config, string key)
    {
        return config.TextParameters.TryGetValue(key, out JsonElement value) && value.ValueKind == JsonValueKind.True;
    }
}
