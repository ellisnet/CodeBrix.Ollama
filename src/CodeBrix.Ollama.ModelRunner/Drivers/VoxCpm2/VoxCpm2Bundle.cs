using System;
using System.Collections.Generic;
using System.Globalization;
using System.Text.Json;

namespace CodeBrix.Ollama.ModelRunner;

/// <summary>
/// What an exported VoxCPM2 bundle says about itself, read out of the <c>voxcpm2.json</c> that travels with its
/// seven graphs, checked for consistency, and then held against each graph as it is loaded.
/// </summary>
/// <remarks>
/// <para>
/// THE CONTRACT (<c>codebrix.voxcpm2.v1</c>, written by CodeBrix.Ollama.ModelManager's <c>ExportRoute.VoxCpm2</c>
/// from the original <c>openbmb/VoxCPM2</c> checkpoint). The version is part of the format string, so a bundle of
/// another version is refused by the format check. Seven graphs, one per role: <c>text_embedding</c>,
/// <c>base_lm</c> (the text-semantic LM with its key/value cache and the FSQ), <c>residual_lm</c> (the residual
/// acoustic LM with its cache), <c>local_encoder</c>, <c>local_dit</c>, <c>heads</c> and
/// <c>audio_vae_decoder</c>; the tokenizer's own files; and every constant the generation loop needs. The driver
/// takes its sizes from here rather than from constants of its own, and checks that they agree with each other
/// and with the shapes each graph declares, so a bundle that is internally inconsistent is refused at load
/// rather than failing in the middle of a synthesis.
/// </para>
/// <para>
/// A graph that declares an input the driver does not feed, or lacks one it does, is refused too: an export
/// that grew a new input (a <c>dt</c> for mean mode, say) is a different contract.
/// </para>
/// </remarks>
internal sealed class VoxCpm2Bundle
{
    /// <summary>The metadata file's name in the bundle.</summary>
    internal const string MetadataFileName = "voxcpm2.json";

    /// <summary>The only format, and so the only version, this reader understands.</summary>
    internal const string Format = "codebrix.voxcpm2.v1";

    /// <summary>The kind the metadata names.</summary>
    internal const string Kind = "voxcpm2";

    /// <summary>The tokenizer file the bundle must carry.</summary>
    internal const string TokenizerFileName = "tokenizer.json";

    /// <summary>The tokenizer configuration the bundle must carry, for the added tokens transformers registers.</summary>
    internal const string TokenizerConfigFileName = "tokenizer_config.json";

    /// <summary>The role of the text-embedding graph.</summary>
    internal const string TextEmbeddingRole = "text_embedding";

    /// <summary>The role of the text-semantic language model graph.</summary>
    internal const string BaseLmRole = "base_lm";

    /// <summary>The role of the residual acoustic language model graph.</summary>
    internal const string ResidualLmRole = "residual_lm";

    /// <summary>The role of the local encoder graph.</summary>
    internal const string LocalEncoderRole = "local_encoder";

    /// <summary>The role of the local diffusion transformer graph.</summary>
    internal const string LocalDitRole = "local_dit";

    /// <summary>The role of the heads graph.</summary>
    internal const string HeadsRole = "heads";

    /// <summary>The role of the audio VAE decoder graph.</summary>
    internal const string AudioDecoderRole = "audio_vae_decoder";

    /// <summary>Every role, largest graph first: the order they are loaded in, because a load briefly needs more than it keeps.</summary>
    internal static readonly string[] Roles =
    {
        BaseLmRole, TextEmbeddingRole, ResidualLmRole, LocalDitRole, LocalEncoderRole, AudioDecoderRole, HeadsRole,
    };

    private const string KvLayout = "[1, num_kv_heads, positions, head_dim]";
    private const string LayerToken = "{layer}";

    private readonly Dictionary<string, VoxCpm2GraphInfo> graphs;

    private VoxCpm2Bundle(Dictionary<string, VoxCpm2GraphInfo> graphs)
    {
        this.graphs = graphs;
    }

    /// <summary>The weights' precision as the export names it: <c>int8</c> or <c>fp32</c>.</summary>
    internal string Precision { get; private init; }

    /// <summary>The token embedding table's rows, which is the tokenizer's whole size.</summary>
    internal int VocabularySize { get; private init; }

    /// <summary>The width of both language models.</summary>
    internal int HiddenSize { get; private init; }

    /// <summary>Latent frames per patch: one language-model step writes this many.</summary>
    internal int PatchSize { get; private init; }

    /// <summary>Latent channels.</summary>
    internal int FeatureSize { get; private init; }

    /// <summary>The width of the diffusion transformer's conditioning <c>mu</c>: two tokens of its hidden size.</summary>
    internal int DitConditionSize { get; private init; }

    /// <summary>The token that starts the audio, appended after the text.</summary>
    internal int AudioStartToken { get; private init; }

    /// <summary>The positions the text-semantic LM's cache can hold: the prompt plus every step.</summary>
    internal int MaxPositions { get; private init; }

    /// <summary>The text-semantic LM's layers, each with a key and a value cache input.</summary>
    internal int BaseLayers { get; private init; }

    /// <summary>The residual LM's layers, each with a key and a value cache input.</summary>
    internal int ResidualLayers { get; private init; }

    /// <summary>Key/value heads in every cache.</summary>
    internal int KvHeads { get; private init; }

    /// <summary>The width of one key/value head.</summary>
    internal int HeadDim { get; private init; }

    /// <summary>The cache input names, with <c>{layer}</c> where the layer number goes.</summary>
    internal string PastKeyPattern { get; private init; }

    /// <summary>The cache input names for the values.</summary>
    internal string PastValuePattern { get; private init; }

    /// <summary>The cache output names for the keys.</summary>
    internal string PresentKeyPattern { get; private init; }

    /// <summary>The cache output names for the values.</summary>
    internal string PresentValuePattern { get; private init; }

    /// <summary>The publisher's default Euler steps.</summary>
    internal int InferenceTimesteps { get; private init; }

    /// <summary>The publisher's default classifier-free guidance scale.</summary>
    internal double CfgValue { get; private init; }

    /// <summary>The stop head is obeyed only at a step <c>i &gt; MinLen</c>.</summary>
    internal int MinLen { get; private init; }

    /// <summary>The longest generation the publisher's call allows, in patches.</summary>
    internal int MaxLen { get; private init; }

    /// <summary>The patches allowed per text token: <c>int(L * MaxLenRatio + MaxLenOffset)</c>.</summary>
    internal double MaxLenRatio { get; private init; }

    /// <summary>The patches allowed on top of <see cref="MaxLenRatio"/>.</summary>
    internal double MaxLenOffset { get; private init; }

    /// <summary>The publisher's default for retrying a bad case.</summary>
    internal bool RetryBadCase { get; private init; }

    /// <summary>The publisher's default number of attempts.</summary>
    internal int RetryBadCaseMaxTimes { get; private init; }

    /// <summary>An attempt of at least <c>L * this</c> patches is a bad case.</summary>
    internal double RetryBadCaseRatioThreshold { get; private init; }

    /// <summary>The flow matcher's noise scale.</summary>
    internal double Temperature { get; private init; }

    /// <summary>The sway sampling coefficient of the time schedule.</summary>
    internal double SwayCoefficient { get; private init; }

    /// <summary>Whether CFG-Zero* guidance is used.</summary>
    internal bool UseCfgZeroStar { get; private init; }

    /// <summary>The small number added to the unconditional norm in CFG-Zero*.</summary>
    internal double CfgZeroStarEpsilon { get; private init; }

    /// <summary>The fraction of the schedule's points whose steps CFG-Zero* skips (at least one).</summary>
    internal double ZeroInitFraction { get; private init; }

    /// <summary>The output's sample frames per second.</summary>
    internal int SampleRate { get; private init; }

    /// <summary>Output samples per latent frame.</summary>
    internal int SamplesPerLatentFrame { get; private init; }

    /// <summary>Latent frames of history a chunk needs for its decode to equal a whole decode.</summary>
    internal int LeftContextFrames { get; private init; }

    /// <summary>The ids appended after the text's tokens.</summary>
    internal IReadOnlyList<int> AppendTokenIds { get; private init; }

    /// <summary>The graph a role names.</summary>
    /// <param name="role">The role.</param>
    /// <returns>Its description.</returns>
    internal VoxCpm2GraphInfo Graph(string role) => graphs[role];

    /// <summary>A cache name for one layer.</summary>
    /// <param name="pattern">One of the four patterns.</param>
    /// <param name="layer">The layer.</param>
    /// <returns>The name.</returns>
    internal static string LayerName(string pattern, int layer) =>
        pattern.Replace(LayerToken, layer.ToString(CultureInfo.InvariantCulture), StringComparison.Ordinal);

    /// <summary>Reads the metadata out of its text and checks that it is consistent.</summary>
    /// <param name="json">The file's text.</param>
    /// <param name="source">Where it came from, for messages.</param>
    /// <returns>The bundle.</returns>
    /// <exception cref="ModelLoadException">It is not JSON, not this format, or not consistent.</exception>
    internal static VoxCpm2Bundle Parse(string json, string source)
    {
        JsonDocument document;
        try
        {
            document = JsonDocument.Parse(json);
        }
        catch (JsonException exception)
        {
            throw new ModelLoadException($"'{source}' is not JSON: {exception.Message}", exception);
        }

        using (document)
        {
            JsonElement root = document.RootElement;
            if (root.ValueKind != JsonValueKind.Object) throw Refuse(source, "it is not a JSON object");

            string format = ReadString(root, "format", source);
            if (!string.Equals(format, Format, StringComparison.Ordinal))
            {
                throw Refuse(source, $"its format is '{format}', and this library reads '{Format}'");
            }

            string kind = ReadString(root, "kind", source);
            if (!string.Equals(kind, Kind, StringComparison.Ordinal))
            {
                throw Refuse(source, $"its kind is '{kind}', not '{Kind}'");
            }

            string precision = ReadString(root, "precision", source);
            JsonElement model = ReadObject(root, "model", source);
            JsonElement kv = ReadObject(root, "kv_cache", source);
            JsonElement generation = ReadObject(root, "generation", source);
            JsonElement audio = ReadObject(root, "audio", source);
            JsonElement tokenizer = ReadObject(root, "tokenizer", source);

            int vocabularySize = ReadPositiveInt(model, "vocab_size", source);
            int hidden = ReadPositiveInt(model, "hidden_size", source);
            int patch = ReadPositiveInt(model, "patch_size", source);
            int feature = ReadPositiveInt(model, "feat_dim", source);
            int ditHidden = ReadPositiveInt(model, "dit_hidden_size", source);
            int audioStart = ReadInt(model, "audio_start_token", source);
            if (audioStart < 0 || audioStart >= vocabularySize)
            {
                throw Refuse(source, $"its audio_start_token {audioStart} is outside a vocabulary of {vocabularySize}");
            }

            string layout = ReadString(kv, "layout", source);
            if (!string.Equals(layout, KvLayout, StringComparison.Ordinal))
            {
                throw Refuse(source, $"its key/value cache layout is '{layout}', and this library feeds '{KvLayout}'");
            }

            string kvType = ReadString(kv, "type", source);
            if (!string.Equals(kvType, "float32", StringComparison.Ordinal))
            {
                throw Refuse(source, $"its key/value cache is {kvType}, not float32");
            }

            int maxPositions = ReadPositiveInt(kv, "max_positions", source);
            int modelMax = ReadPositiveInt(model, "max_length", source);
            if (modelMax != maxPositions)
            {
                throw Refuse(source, $"its model.max_length ({modelMax}) and kv_cache.max_positions ({maxPositions}) disagree");
            }

            int kvHeads = ReadPositiveInt(kv, "num_kv_heads", source);
            int headDim = ReadPositiveInt(kv, "head_dim", source);
            string pastKey = ReadPattern(kv, "past_key", source);
            string pastValue = ReadPattern(kv, "past_value", source);
            string presentKey = ReadPattern(kv, "present_key", source);
            string presentValue = ReadPattern(kv, "present_value", source);

            Dictionary<string, VoxCpm2GraphInfo> graphs = ReadGraphs(root, source);
            JsonElement layerCounts = ReadObject(kv, "graphs", source);
            int baseLayers = ReadPositiveInt(layerCounts, graphs[BaseLmRole].File, source);
            int residualLayers = ReadPositiveInt(layerCounts, graphs[ResidualLmRole].File, source);

            int inferenceTimesteps = ReadPositiveInt(generation, "inference_timesteps", source);
            double cfgValue = ReadFinite(generation, "cfg_value", source);
            int minLen = ReadInt(generation, "min_len", source);
            int maxLen = ReadPositiveInt(generation, "max_len", source);
            if (minLen < 0) throw Refuse(source, $"its min_len is {minLen}");

            double maxLenRatio = ReadPositive(generation, "max_len_ratio", source);
            double maxLenOffset = ReadFinite(generation, "max_len_offset", source);
            bool retry = ReadBool(generation, "retry_badcase", source);
            int retryTimes = ReadPositiveInt(generation, "retry_badcase_max_times", source);
            double threshold = ReadPositive(generation, "retry_badcase_ratio_threshold", source);
            double temperature = ReadFinite(generation, "temperature", source);
            if (temperature < 0) throw Refuse(source, $"its temperature is {temperature}");

            double sway = ReadFinite(generation, "sway_sampling_coef", source);
            bool zeroStar = ReadBool(generation, "use_cfg_zero_star", source);
            double epsilon = ReadFinite(generation, "cfg_zero_star_epsilon", source);
            double zeroInit = ReadFinite(generation, "zero_init_fraction", source);
            if (epsilon < 0 || zeroInit < 0)
            {
                throw Refuse(source, "its cfg_zero_star_epsilon and zero_init_fraction must not be negative");
            }

            string noise = ReadString(generation, "noise", source);
            if (!string.Equals(noise, "standard_normal", StringComparison.Ordinal))
            {
                throw Refuse(source, $"its noise is '{noise}', and this library draws 'standard_normal' only");
            }

            long[] noiseShape = ReadLongs(generation, "noise_shape", source);
            if (noiseShape.Length != 3 || noiseShape[0] != 1 || noiseShape[1] != feature || noiseShape[2] != patch)
            {
                throw Refuse(source, $"its noise_shape [{string.Join(", ", noiseShape)}] is not [1, feat_dim, patch_size] = [1, {feature}, {patch}]");
            }

            int sampleRate = ReadPositiveInt(audio, "sample_rate", source);
            int perFrame = ReadPositiveInt(audio, "samples_per_latent_frame", source);
            int perPatch = ReadPositiveInt(audio, "samples_per_patch", source);
            int framesPerPatch = ReadPositiveInt(audio, "latent_frames_per_patch", source);
            int leftContext = ReadInt(audio, "left_context_frames", source);
            if (framesPerPatch != patch)
            {
                throw Refuse(source, $"its audio.latent_frames_per_patch ({framesPerPatch}) is not model.patch_size ({patch})");
            }

            if ((long)perFrame * patch != perPatch)
            {
                throw Refuse(source, $"its audio.samples_per_patch ({perPatch}) is not samples_per_latent_frame ({perFrame}) times patch_size ({patch})");
            }

            if (leftContext < 0) throw Refuse(source, $"its left_context_frames is {leftContext}");

            if (ReadBool(tokenizer, "add_special_tokens", source))
            {
                throw Refuse(source, "it asks for the tokenizer's special tokens to be added, and VoxCPM2 tokenizes without them");
            }

            List<string> tokenizerFiles = ReadStrings(tokenizer, "files", source);
            if (!tokenizerFiles.Contains(TokenizerFileName) || !tokenizerFiles.Contains(TokenizerConfigFileName))
            {
                throw Refuse(source, $"its tokenizer files do not include both '{TokenizerFileName}' and '{TokenizerConfigFileName}'");
            }

            long[] append = ReadLongs(tokenizer, "append_token_ids", source);
            if (append.Length != 1 || append[0] != audioStart)
            {
                throw Refuse(source, $"it appends [{string.Join(", ", append)}] to the text, and VoxCPM2's voice design appends [{audioStart}] (<|audio_start|>) only");
            }

            VoxCpm2Bundle bundle = new VoxCpm2Bundle(graphs)
            {
                Precision = precision,
                VocabularySize = vocabularySize,
                HiddenSize = hidden,
                PatchSize = patch,
                FeatureSize = feature,
                DitConditionSize = checked(2 * ditHidden),
                AudioStartToken = audioStart,
                MaxPositions = maxPositions,
                BaseLayers = baseLayers,
                ResidualLayers = residualLayers,
                KvHeads = kvHeads,
                HeadDim = headDim,
                PastKeyPattern = pastKey,
                PastValuePattern = pastValue,
                PresentKeyPattern = presentKey,
                PresentValuePattern = presentValue,
                InferenceTimesteps = inferenceTimesteps,
                CfgValue = cfgValue,
                MinLen = minLen,
                MaxLen = maxLen,
                MaxLenRatio = maxLenRatio,
                MaxLenOffset = maxLenOffset,
                RetryBadCase = retry,
                RetryBadCaseMaxTimes = retryTimes,
                RetryBadCaseRatioThreshold = threshold,
                Temperature = temperature,
                SwayCoefficient = sway,
                UseCfgZeroStar = zeroStar,
                CfgZeroStarEpsilon = epsilon,
                ZeroInitFraction = zeroInit,
                SampleRate = sampleRate,
                SamplesPerLatentFrame = perFrame,
                LeftContextFrames = leftContext,
                AppendTokenIds = new[] { audioStart },
            };

            bundle.CheckDeclaredInterfaces(root, source);
            return bundle;
        }
    }

    /// <summary>The bundle file names every graph needs: each graph file and each weights side file.</summary>
    /// <returns>The names.</returns>
    internal IEnumerable<string> GraphFileNames()
    {
        foreach (string role in Roles)
        {
            VoxCpm2GraphInfo info = graphs[role];
            yield return info.File;
            if (info.Data != null) yield return info.Data;
        }
    }

    /// <summary>Holds a loaded graph to what the metadata says it takes and gives: the same names and element types.</summary>
    /// <param name="role">The graph's role.</param>
    /// <param name="metadata">What the loaded graph declares.</param>
    /// <exception cref="ModelLoadException">An input or output is missing, extra, or of another element type.</exception>
    internal void CheckGraph(string role, OnnxModelMetadata metadata)
    {
        VoxCpm2GraphInfo info = graphs[role];
        Compare(info, "input", info.Inputs, metadata.Inputs, true);
        Compare(info, "output", info.Outputs, metadata.Outputs, false);
    }

    private static void Compare(
        VoxCpm2GraphInfo info,
        string what,
        IReadOnlyDictionary<string, OnnxElementType> declared,
        IReadOnlyList<OnnxValueMetadata> actual,
        bool exact)
    {
        Dictionary<string, OnnxElementType> found = new Dictionary<string, OnnxElementType>(StringComparer.Ordinal);
        foreach (OnnxValueMetadata value in actual) found[value.Name] = value.ElementType;

        foreach (KeyValuePair<string, OnnxElementType> entry in declared)
        {
            if (!found.TryGetValue(entry.Key, out OnnxElementType type))
            {
                throw new ModelLoadException(
                    $"The VoxCPM2 graph '{info.File}' ({info.Role}) has no {what} '{entry.Key}', which voxcpm2.json declares.");
            }

            if (type != entry.Value)
            {
                throw new ModelLoadException(
                    $"The VoxCPM2 graph '{info.File}' ({info.Role}) {what} '{entry.Key}' is {type}, and voxcpm2.json says {entry.Value}.");
            }
        }

        if (!exact) return;

        foreach (string name in found.Keys)
        {
            if (!declared.ContainsKey(name))
            {
                throw new ModelLoadException(
                    $"The VoxCPM2 graph '{info.File}' ({info.Role}) takes an {what} '{name}' that voxcpm2.json does not declare.");
            }
        }
    }

    /// <summary>
    /// Holds every graph's declared inputs and outputs to the ones the driver feeds and reads, with their element
    /// types and every fixed dimension the constants imply.
    /// </summary>
    private void CheckDeclaredInterfaces(JsonElement root, string source)
    {
        long h = HiddenSize;
        long kv = KvHeads;
        long hd = HeadDim;
        long d = FeatureSize;
        long p = PatchSize;
        long mu = DitConditionSize;
        Dictionary<string, JsonElement> declarations = DeclaredGraphs(root, source);

        List<Expected> embeddingIn = new List<Expected> { new("input_ids", "int64", 1, null) };
        List<Expected> embeddingOut = new List<Expected> { new("inputs_embeds", "float32", 1, null, h) };

        List<Expected> baseIn = new List<Expected> { new("inputs_embeds", "float32", 1, null, h) };
        List<Expected> baseOut = new List<Expected>
        {
            new("hidden_states", "float32", 1, null, h),
            new("fsq_hidden_states", "float32", 1, null, h),
        };
        AddCache(baseIn, baseOut, BaseLayers, kv, hd);

        List<Expected> residualIn = new List<Expected>
        {
            new("lm_hidden_states", "float32", 1, null, h),
            new("audio_embeds", "float32", 1, null, h),
        };
        List<Expected> residualOut = new List<Expected> { new("hidden_states", "float32", 1, null, h) };
        AddCache(residualIn, residualOut, ResidualLayers, kv, hd);

        Check(declarations, TextEmbeddingRole, embeddingIn, embeddingOut, source);
        Check(declarations, BaseLmRole, baseIn, baseOut, source);
        Check(declarations, ResidualLmRole, residualIn, residualOut, source);
        Check(declarations, LocalEncoderRole,
            new List<Expected> { new("audio_features", "float32", null, p, d) },
            new List<Expected> { new("audio_embeds", "float32", null, h) },
            source);
        Check(declarations, LocalDitRole,
            new List<Expected>
            {
                new("x", "float32", null, d, p),
                new("mu", "float32", null, mu),
                new("t", "float32", (long?)null),
                new("cond", "float32", null, d, p),
            },
            new List<Expected> { new("velocity", "float32", null, d, p) },
            source);
        Check(declarations, HeadsRole,
            new List<Expected> { new("lm_hidden", "float32", null, h), new("residual_hidden", "float32", null, h) },
            new List<Expected> { new("dit_mu", "float32", null, mu), new("stop_logits", "float32", null, 2) },
            source);
        Check(declarations, AudioDecoderRole,
            new List<Expected> { new("latents", "float32", null, d, null) },
            new List<Expected> { new("audio", "float32", null, 1, null) },
            source);
    }

    private void AddCache(List<Expected> inputs, List<Expected> outputs, int layers, long kv, long hd)
    {
        for (int layer = 0; layer < layers; layer++)
        {
            inputs.Add(new Expected(LayerName(PastKeyPattern, layer), "float32", 1, kv, null, hd));
            inputs.Add(new Expected(LayerName(PastValuePattern, layer), "float32", 1, kv, null, hd));
            outputs.Add(new Expected(LayerName(PresentKeyPattern, layer), "float32", 1, kv, null, hd));
            outputs.Add(new Expected(LayerName(PresentValuePattern, layer), "float32", 1, kv, null, hd));
        }
    }

    private static void Check(
        Dictionary<string, JsonElement> declarations,
        string role,
        List<Expected> inputs,
        List<Expected> outputs,
        string source)
    {
        JsonElement graph = declarations[role];
        CheckValues(graph, role, "inputs", inputs, true, source);
        CheckValues(graph, role, "outputs", outputs, false, source);
    }

    private static void CheckValues(
        JsonElement graph, string role, string what, List<Expected> expected, bool exact, string source)
    {
        Dictionary<string, JsonElement> declared = new Dictionary<string, JsonElement>(StringComparer.Ordinal);
        foreach (JsonElement value in ReadArray(graph, what, source))
        {
            declared[ReadString(value, "name", source)] = value;
        }

        foreach (Expected value in expected)
        {
            if (!declared.TryGetValue(value.Name, out JsonElement entry))
            {
                throw Refuse(source, $"its {role} graph does not declare the {what.TrimEnd('s')} '{value.Name}' the driver uses");
            }

            string type = ReadString(entry, "type", source);
            if (!string.Equals(type, value.Type, StringComparison.Ordinal))
            {
                throw Refuse(source, $"its {role} graph's '{value.Name}' is {type}, not {value.Type}");
            }

            List<JsonElement> dims = ReadArray(entry, "dims", source);
            if (dims.Count != value.Dims.Length)
            {
                throw Refuse(source, $"its {role} graph's '{value.Name}' has {dims.Count} dimensions, not {value.Dims.Length}");
            }

            for (int i = 0; i < dims.Count; i++)
            {
                long? wanted = value.Dims[i];
                if (wanted == null) continue;
                if (dims[i].ValueKind != JsonValueKind.Number || !dims[i].TryGetInt64(out long actual) || actual != wanted.Value)
                {
                    throw Refuse(source, $"its {role} graph's '{value.Name}' dimension {i} is {dims[i]}, and the constants make it {wanted.Value}");
                }
            }
        }

        if (!exact) return;

        foreach (string name in declared.Keys)
        {
            bool known = false;
            foreach (Expected value in expected) known |= string.Equals(value.Name, name, StringComparison.Ordinal);
            if (!known) throw Refuse(source, $"its {role} graph declares an input '{name}' the driver does not feed");
        }
    }

    private static Dictionary<string, JsonElement> DeclaredGraphs(JsonElement root, string source)
    {
        Dictionary<string, JsonElement> declared = new Dictionary<string, JsonElement>(StringComparer.Ordinal);
        foreach (JsonElement graph in ReadArray(root, "graphs", source)) declared[ReadString(graph, "role", source)] = graph;
        return declared;
    }

    private static Dictionary<string, VoxCpm2GraphInfo> ReadGraphs(JsonElement root, string source)
    {
        Dictionary<string, VoxCpm2GraphInfo> graphs = new Dictionary<string, VoxCpm2GraphInfo>(StringComparer.Ordinal);
        HashSet<string> files = new HashSet<string>(StringComparer.Ordinal);

        foreach (JsonElement graph in ReadArray(root, "graphs", source))
        {
            if (graph.ValueKind != JsonValueKind.Object) throw Refuse(source, "an entry of 'graphs' is not an object");

            string role = ReadString(graph, "role", source);
            if (Array.IndexOf(Roles, role) < 0) throw Refuse(source, $"it declares a graph with the unknown role '{role}'");
            if (graphs.ContainsKey(role)) throw Refuse(source, $"it declares the {role} graph twice");

            string file = ReadString(graph, "file", source);
            string data = null;
            if (graph.TryGetProperty("data", out JsonElement dataValue) && dataValue.ValueKind != JsonValueKind.Null)
            {
                if (dataValue.ValueKind != JsonValueKind.String || string.IsNullOrWhiteSpace(dataValue.GetString()))
                {
                    throw Refuse(source, $"its {role} graph's 'data' is neither a file name nor null");
                }

                data = dataValue.GetString();
            }

            if (!files.Add(file) || (data != null && !files.Add(data)))
            {
                throw Refuse(source, $"its {role} graph shares a file name with another graph");
            }

            graphs[role] = new VoxCpm2GraphInfo(
                role, file, data, ReadTypes(graph, "inputs", role, source), ReadTypes(graph, "outputs", role, source));
        }

        foreach (string role in Roles)
        {
            if (!graphs.ContainsKey(role)) throw Refuse(source, $"it declares no {role} graph");
        }

        return graphs;
    }

    private static Dictionary<string, OnnxElementType> ReadTypes(JsonElement graph, string what, string role, string source)
    {
        Dictionary<string, OnnxElementType> types = new Dictionary<string, OnnxElementType>(StringComparer.Ordinal);
        foreach (JsonElement value in ReadArray(graph, what, source))
        {
            string name = ReadString(value, "name", source);
            string type = ReadString(value, "type", source);
            OnnxElementType element = type switch
            {
                "float32" => OnnxElementType.Float,
                "int64" => OnnxElementType.Int64,
                _ => throw Refuse(source, $"its {role} graph's '{name}' is {type}, and the driver feeds and reads float32 and int64 only"),
            };

            if (!types.TryAdd(name, element)) throw Refuse(source, $"its {role} graph declares '{name}' twice");
        }

        return types;
    }

    private static string ReadPattern(JsonElement parent, string name, string source)
    {
        string pattern = ReadString(parent, name, source);
        if (!pattern.Contains(LayerToken, StringComparison.Ordinal))
        {
            throw Refuse(source, $"its kv_cache.{name} '{pattern}' has no {LayerToken} in it");
        }

        return pattern;
    }

    private static JsonElement ReadObject(JsonElement parent, string name, string source)
    {
        if (!parent.TryGetProperty(name, out JsonElement value) || value.ValueKind != JsonValueKind.Object)
        {
            throw Refuse(source, $"it has no '{name}' object");
        }

        return value;
    }

    private static List<JsonElement> ReadArray(JsonElement parent, string name, string source)
    {
        if (parent.ValueKind != JsonValueKind.Object || !parent.TryGetProperty(name, out JsonElement value)
            || value.ValueKind != JsonValueKind.Array)
        {
            throw Refuse(source, $"it has no '{name}' array where one is needed");
        }

        List<JsonElement> items = new List<JsonElement>();
        foreach (JsonElement item in value.EnumerateArray()) items.Add(item);
        return items;
    }

    private static List<string> ReadStrings(JsonElement parent, string name, string source)
    {
        List<string> values = new List<string>();
        foreach (JsonElement item in ReadArray(parent, name, source))
        {
            if (item.ValueKind != JsonValueKind.String) throw Refuse(source, $"its '{name}' holds something that is not a string");
            values.Add(item.GetString());
        }

        return values;
    }

    private static long[] ReadLongs(JsonElement parent, string name, string source)
    {
        List<JsonElement> items = ReadArray(parent, name, source);
        long[] values = new long[items.Count];
        for (int i = 0; i < values.Length; i++)
        {
            if (items[i].ValueKind != JsonValueKind.Number || !items[i].TryGetInt64(out values[i]))
            {
                throw Refuse(source, $"its '{name}' holds something that is not a whole number");
            }
        }

        return values;
    }

    private static string ReadString(JsonElement parent, string name, string source)
    {
        if (parent.ValueKind != JsonValueKind.Object || !parent.TryGetProperty(name, out JsonElement value)
            || value.ValueKind != JsonValueKind.String || string.IsNullOrWhiteSpace(value.GetString()))
        {
            throw Refuse(source, $"it has no '{name}' string where one is needed");
        }

        return value.GetString();
    }

    private static int ReadInt(JsonElement parent, string name, string source)
    {
        if (!parent.TryGetProperty(name, out JsonElement value) || value.ValueKind != JsonValueKind.Number
            || !value.TryGetInt32(out int number))
        {
            throw Refuse(source, $"it has no whole-number '{name}'");
        }

        return number;
    }

    private static int ReadPositiveInt(JsonElement parent, string name, string source)
    {
        int value = ReadInt(parent, name, source);
        if (value < 1) throw Refuse(source, $"its '{name}' is {value.ToString(CultureInfo.InvariantCulture)}, not positive");
        return value;
    }

    private static double ReadFinite(JsonElement parent, string name, string source)
    {
        if (!parent.TryGetProperty(name, out JsonElement value) || value.ValueKind != JsonValueKind.Number
            || !value.TryGetDouble(out double number) || !double.IsFinite(number))
        {
            throw Refuse(source, $"it has no finite number '{name}'");
        }

        return number;
    }

    private static double ReadPositive(JsonElement parent, string name, string source)
    {
        double value = ReadFinite(parent, name, source);
        if (value <= 0) throw Refuse(source, $"its '{name}' is {value.ToString(CultureInfo.InvariantCulture)}, not positive");
        return value;
    }

    private static bool ReadBool(JsonElement parent, string name, string source)
    {
        if (!parent.TryGetProperty(name, out JsonElement value)
            || (value.ValueKind != JsonValueKind.True && value.ValueKind != JsonValueKind.False))
        {
            throw Refuse(source, $"it has no true-or-false '{name}'");
        }

        return value.ValueKind == JsonValueKind.True;
    }

    private static ModelLoadException Refuse(string source, string reason)
    {
        return new ModelLoadException($"The VoxCPM2 bundle metadata '{source}' cannot be used: {reason}.");
    }

    /// <summary>One input or output the driver needs: its name, its type, and its dimensions, null where any is fine.</summary>
    private sealed class Expected
    {
        internal Expected(string name, string type, params long?[] dims)
        {
            Name = name;
            Type = type;
            Dims = dims;
        }

        internal string Name { get; }

        internal string Type { get; }

        internal long?[] Dims { get; }
    }
}
