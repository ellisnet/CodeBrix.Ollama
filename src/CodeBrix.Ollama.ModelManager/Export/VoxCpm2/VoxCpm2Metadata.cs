using System;
using System.Collections.Generic;
using System.IO;
using System.Text;
using System.Text.Json;
using CodeBrix.Ollama.Core;

namespace CodeBrix.Ollama.ModelManager;

/// <summary>One graph the VoxCPM2 export wrote, as <c>voxcpm2.json</c> describes it.</summary>
internal sealed class VoxCpm2WrittenGraph
{
    internal VoxCpm2WrittenGraph(string role, string file, string dataFile, long fileBytes, long dataBytes,
        OnnxModelProto model)
    {
        Role = role;
        File = file;
        DataFile = dataFile;
        FileBytes = fileBytes;
        DataBytes = dataBytes;
        Model = model ?? throw new ArgumentNullException(nameof(model));
    }

    /// <summary>What the graph is for, for example <c>base_lm</c>.</summary>
    internal string Role { get; }

    /// <summary>The graph's file name.</summary>
    internal string File { get; }

    /// <summary>The side file's name, or <see langword="null"/> when every weight is inside the graph.</summary>
    internal string DataFile { get; }

    internal long FileBytes { get; }

    internal long DataBytes { get; }

    /// <summary>The model as written: its inputs, outputs, nodes and operator sets.</summary>
    internal OnnxModelProto Model { get; }
}

/// <summary>
/// Writes <c>voxcpm2.json</c>, the machine-readable contract a runner reads instead of opening the graphs: every
/// graph's file, side file, inputs and outputs, the key-value cache layout, every constant of the generation loop,
/// the audio's rates, the tokenization recipe and where the weights came from.
/// </summary>
/// <remarks>
/// The file is deterministic: the same model, the same source and the same options always write the same bytes.
/// The keys are spelled the way the publisher's code spells the same values, where it has a name for them.
/// </remarks>
internal static class VoxCpm2Metadata
{
    /// <summary>The format the file declares, which a reader checks before it reads anything else.</summary>
    internal const string Format = "codebrix.voxcpm2.v1";

    /// <summary>The metadata file's name.</summary>
    internal const string FileName = "voxcpm2.json";

    internal static string Write(VoxCpm2Config config, VoxCpm2AudioVaeLayout vae, VoxCpm2LinearFormat format,
        IReadOnlyList<VoxCpm2WrittenGraph> graphs, IReadOnlyList<string> tokenizerFiles, VoxCpm2ExportSource source,
        VoxCpm2CheckpointPlan modelPlan, VoxCpm2CheckpointPlan vaePlan, int bucket)
    {
        if (config == null)
        {
            throw new ArgumentNullException(nameof(config));
        }

        using var buffer = new MemoryStream();
        using (var json = new Utf8JsonWriter(buffer, new JsonWriterOptions { Indented = true }))
        {
            json.WriteStartObject();
            json.WriteString("format", Format);
            json.WriteString("kind", "voxcpm2");
            json.WriteNumber("opset", VoxCpm2GraphWriter.OpsetVersion);
            json.WriteNumber("contrib_opset", VoxCpm2GraphWriter.ContribOpsetVersion);
            json.WriteString("precision", format == VoxCpm2LinearFormat.Int8 ? "int8" : "fp32");

            json.WriteStartObject("linear_weights");
            if (format == VoxCpm2LinearFormat.Int8)
            {
                json.WriteString("operator", "MatMulNBits");
                json.WriteString("domain", VoxCpm2GraphWriter.ContribDomain);
                json.WriteNumber("bits", VoxCpm2BlockQuantizer.Bits);
                json.WriteNumber("block_size", VoxCpm2BlockQuantizer.BlockSize);
                json.WriteBoolean("symmetric", true);
                json.WriteNumber("zero_point", VoxCpm2BlockQuantizer.ZeroPoint);
                json.WriteString("scale", "max_abs_of_block / 127");
                json.WriteString("rounding", "half_to_even");
            }
            else
            {
                json.WriteString("operator", "MatMul");
                json.WriteString("domain", string.Empty);
                json.WriteNumber("bits", 32);
            }

            json.WriteString("applies_to", "q/k/v (packed), o, gate, up and down projections of base_lm, " +
                "residual_lm, the local encoder and the local DiT; every other weight is float32");
            json.WriteEndObject();

            WriteModel(json, config);
            WriteGraphs(json, graphs);
            WriteCache(json, config);
            WriteGeneration(json, config);
            WriteAudio(json, config, vae, bucket);
            WriteTokenizer(json, config, tokenizerFiles);

            json.WriteStartObject("source");
            WriteNullableString(json, "model", source.Model);
            WriteNullableString(json, "repository", source.Repository);
            WriteNullableString(json, "revision", source.Revision);
            json.WriteString("model_checkpoint", VoxCpm2Export.ModelCheckpointFileName);
            json.WriteString("model_dtype", modelPlan.DataTypes);
            json.WriteNumber("model_tensors_read", modelPlan.Consumed.Count);
            json.WriteString("audio_vae_checkpoint", VoxCpm2Export.AudioVaeCheckpointFileName);
            json.WriteString("audio_vae_dtype", vaePlan.DataTypes);
            WriteNullableString(json, "audio_vae_weight_norm", vaePlan.WeightNormNaming);
            json.WriteNumber("audio_vae_tensors_read", vaePlan.Consumed.Count);
            json.WriteNumber("audio_vae_tensors_skipped", vaePlan.Skipped.Count);
            json.WriteEndObject();

            json.WriteStartObject("reference");
            json.WriteString("repository", VoxCpm2Export.ReferenceRepository);
            json.WriteString("commit", VoxCpm2Export.ReferenceCommit);
            json.WriteEndObject();

            json.WriteEndObject();
        }

        return Encoding.UTF8.GetString(buffer.ToArray()) + "\n";
    }

    private static void WriteModel(Utf8JsonWriter json, VoxCpm2Config config)
    {
        json.WriteStartObject("model");
        json.WriteString("architecture", VoxCpm2Config.Architecture);
        json.WriteNumber("vocab_size", config.VocabSize);
        json.WriteNumber("hidden_size", config.BaseLm.HiddenSize);
        json.WriteNumber("patch_size", config.PatchSize);
        json.WriteNumber("feat_dim", config.FeatureDim);
        json.WriteNumber("scalar_quantization_latent_dim", config.FsqLatentDim);
        json.WriteNumber("scalar_quantization_scale", config.FsqScale);
        json.WriteNumber("max_length", config.MaxLength);
        json.WriteNumber("audio_start_token", config.AudioStartToken);
        json.WriteNumber("bos_token_id", config.BosTokenId);
        json.WriteNumber("eos_token_id", config.EosTokenId);
        json.WriteNumber("dit_hidden_size", config.LocalDit.HiddenSize);
        json.WriteNumber("local_encoder_positions", config.LocalEncoderPositions);
        json.WriteNumber("local_dit_positions", config.LocalDitPositions);
        json.WriteStartObject("stacks");
        WriteStack(json, "base_lm", config.BaseLm, config.MaxLength);
        WriteStack(json, "residual_lm", config.ResidualLm, config.MaxLength);
        WriteStack(json, "local_encoder", config.LocalEncoder, config.LocalEncoderPositions);
        WriteStack(json, "local_dit", config.LocalDit, config.LocalDitPositions);
        json.WriteEndObject();
        json.WriteStartObject("rope");
        json.WriteString("type", VoxCpm2Config.RopeScalingType);
        json.WriteNumber("theta", config.Rope.Theta);
        json.WriteBoolean("long_factor_used", config.Rope.UsesLongFactor);
        json.WriteNumber("scaling_factor", config.Rope.ScalingFactor);
        json.WriteBoolean("interleaved", false);
        json.WriteEndObject();
        json.WriteEndObject();
    }

    private static void WriteStack(Utf8JsonWriter json, string role, VoxCpm2StackConfig stack, int ropePositions)
    {
        json.WriteStartObject(role);
        json.WriteString("module", stack.Module);
        json.WriteNumber("hidden_size", stack.HiddenSize);
        json.WriteNumber("intermediate_size", stack.IntermediateSize);
        json.WriteNumber("num_layers", stack.Layers);
        json.WriteNumber("num_heads", stack.Heads);
        json.WriteNumber("num_kv_heads", stack.KeyValueHeads);
        json.WriteNumber("head_dim", stack.HeadDim);
        json.WriteNumber("rms_norm_eps", stack.Epsilon);
        json.WriteBoolean("rope", stack.Rope);
        json.WriteNumber("rope_positions", stack.Rope ? ropePositions : 0);
        json.WriteBoolean("causal", stack.Causal);
        json.WriteBoolean("kv_cache", stack.Causal);
        json.WriteEndObject();
    }

    private static void WriteGraphs(Utf8JsonWriter json, IReadOnlyList<VoxCpm2WrittenGraph> graphs)
    {
        json.WriteStartArray("graphs");
        foreach (VoxCpm2WrittenGraph graph in graphs)
        {
            json.WriteStartObject();
            json.WriteString("role", graph.Role);
            json.WriteString("file", graph.File);
            WriteNullableString(json, "data", graph.DataFile);
            json.WriteNumber("file_bytes", graph.FileBytes);
            json.WriteNumber("data_bytes", graph.DataBytes);
            json.WriteStartArray("operators");
            var operators = new SortedSet<string>(StringComparer.Ordinal);
            foreach (OnnxNodeProto node in graph.Model.Graph.Nodes)
            {
                operators.Add(string.IsNullOrEmpty(node.Domain) ? node.OpType : node.Domain + ":" + node.OpType);
            }

            foreach (string name in operators)
            {
                json.WriteStringValue(name);
            }

            json.WriteEndArray();
            WriteValues(json, "inputs", graph.Model.Graph.Inputs);
            WriteValues(json, "outputs", graph.Model.Graph.Outputs);
            json.WriteEndObject();
        }

        json.WriteEndArray();
    }

    private static void WriteValues(Utf8JsonWriter json, string name, IReadOnlyList<OnnxValueInfoProto> values)
    {
        json.WriteStartArray(name);
        foreach (OnnxValueInfoProto value in values)
        {
            json.WriteStartObject();
            json.WriteString("name", value.Name);
            OnnxTensorTypeProto tensor = value.Type.TensorType;
            json.WriteString("type", TypeName((OnnxTensorDataType)(tensor.ElementType ?? 0)));
            json.WriteStartArray("dims");
            foreach (OnnxTensorShapeDimension dimension in tensor.Shape.Dimensions)
            {
                if (dimension.DimensionParameter != null)
                {
                    json.WriteStringValue(dimension.DimensionParameter);
                }
                else
                {
                    json.WriteNumberValue(dimension.DimensionValue ?? 0);
                }
            }

            json.WriteEndArray();
            json.WriteEndObject();
        }

        json.WriteEndArray();
    }

    private static void WriteCache(Utf8JsonWriter json, VoxCpm2Config config)
    {
        json.WriteStartObject("kv_cache");
        json.WriteString("past_key", "past_key_values.{layer}.key");
        json.WriteString("past_value", "past_key_values.{layer}.value");
        json.WriteString("present_key", "present.{layer}.key");
        json.WriteString("present_value", "present.{layer}.value");
        json.WriteString("layout", "[1, num_kv_heads, positions, head_dim]");
        json.WriteString("type", "float32");
        json.WriteNumber("max_positions", config.MaxLength);
        json.WriteString("prefill", "past tensors with positions = 0; present = the whole prompt");
        json.WriteString("step", "past = the previous call's present; present positions = past + new positions");
        json.WriteStartObject("graphs");
        json.WriteNumber(VoxCpm2GraphNames.BaseLmFile, config.BaseLm.Layers);
        json.WriteNumber(VoxCpm2GraphNames.ResidualLmFile, config.ResidualLm.Layers);
        json.WriteEndObject();
        json.WriteNumber("num_kv_heads", config.BaseLm.KeyValueHeads);
        json.WriteNumber("head_dim", config.BaseLm.HeadDim);
        json.WriteEndObject();
    }

    private static void WriteGeneration(Utf8JsonWriter json, VoxCpm2Config config)
    {
        json.WriteStartObject("generation");
        json.WriteNumber("inference_timesteps", 10);
        json.WriteNumber("cfg_value", 2.0);
        json.WriteNumber("min_len", 2);
        json.WriteNumber("max_len", 4096);
        json.WriteNumber("max_len_ratio", 6.0);
        json.WriteNumber("max_len_offset", 10);
        json.WriteBoolean("retry_badcase", true);
        json.WriteNumber("retry_badcase_max_times", 3);
        json.WriteNumber("retry_badcase_ratio_threshold", 6.0);
        json.WriteNumber("temperature", 1.0);
        json.WriteNumber("sway_sampling_coef", 1.0);
        json.WriteBoolean("use_cfg_zero_star", true);
        json.WriteNumber("cfg_zero_star_epsilon", 1e-8);
        json.WriteNumber("zero_init_fraction", 0.04);
        json.WriteString("noise", "standard_normal");
        json.WriteStartArray("noise_shape");
        json.WriteNumberValue(1);
        json.WriteNumberValue(config.FeatureDim);
        json.WriteNumberValue(config.PatchSize);
        json.WriteEndArray();
        json.WriteString("time_convention", "t = 1 is noise, t = 0 is data; Euler steps from t_span[0] = 1 down to 0");
        json.WriteEndObject();
    }

    private static void WriteAudio(Utf8JsonWriter json, VoxCpm2Config config, VoxCpm2AudioVaeLayout vae, int bucket)
    {
        int perFrame = vae.SamplesPerFrame;
        json.WriteStartObject("audio");
        json.WriteNumber("sample_rate", config.AudioVae.OutSampleRate);
        json.WriteNumber("samples_per_latent_frame", perFrame);
        json.WriteNumber("samples_per_patch", perFrame * config.PatchSize);
        json.WriteNumber("latent_frames_per_patch", config.PatchSize);
        json.WriteNumber("latent_rate_hz", (double)config.AudioVae.OutSampleRate / perFrame);
        json.WriteNumber("encoder_sample_rate", config.AudioVae.SampleRate);
        json.WriteNumber("sr_condition_bucket", bucket);
        json.WriteNumber("left_context_frames", vae.LeftContextFrames);
        json.WriteString("latent_layout", "[batch, feat_dim, latent_frames]; frame index = patch * patch_size + " +
            "frame within patch");
        json.WriteString("range", "[-1, 1] (tanh)");
        json.WriteEndObject();
    }

    private static void WriteTokenizer(Utf8JsonWriter json, VoxCpm2Config config, IReadOnlyList<string> files)
    {
        json.WriteStartObject("tokenizer");
        json.WriteStartArray("files");
        foreach (string file in files)
        {
            json.WriteStringValue(file);
        }

        json.WriteEndArray();
        json.WriteString("model", "tokenizer.json (Hugging Face tokenizers BPE, byte_fallback, SentencePiece-style " +
            "normalizer Prepend('▁') + Replace(' ', '▁'), no pre-tokenizer)");
        json.WriteBoolean("add_special_tokens", false);
        json.WriteString("text_preprocess", "replace every '\\n' with ' ', then collapse every run of Unicode " +
            "whitespace to one ' '; do not strip");
        json.WriteString("split_multichar_cjk", "a token whose text with every '▁' removed is in the " +
            "vocabulary set S = {t : len(t) >= 2 and every character in U+4E00..U+9FFF} is replaced by its " +
            "characters (the '▁' is dropped); each character is then looked up in the vocabulary, unknown -> 0");
        json.WriteStartArray("append_token_ids");
        json.WriteNumberValue(config.AudioStartToken);
        json.WriteEndArray();
        json.WriteString("prompt", "(voice description)text - plain text, nothing parses the parentheses");
        json.WriteEndObject();
    }

    private static string TypeName(OnnxTensorDataType type) => type switch
    {
        OnnxTensorDataType.Float => "float32",
        OnnxTensorDataType.Int64 => "int64",
        OnnxTensorDataType.Int32 => "int32",
        OnnxTensorDataType.UInt8 => "uint8",
        OnnxTensorDataType.Bool => "bool",
        _ => ((int)type).ToString(System.Globalization.CultureInfo.InvariantCulture)
    };

    private static void WriteNullableString(Utf8JsonWriter json, string name, string value)
    {
        if (value == null)
        {
            json.WriteNull(name);
        }
        else
        {
            json.WriteString(name, value);
        }
    }
}
