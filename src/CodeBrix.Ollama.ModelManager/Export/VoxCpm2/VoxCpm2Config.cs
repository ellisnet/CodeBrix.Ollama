using System;
using System.Collections.Generic;
using System.Globalization;
using System.Text.Json;

namespace CodeBrix.Ollama.ModelManager; //was previously: src/voxcpm/model/voxcpm2.py@300e4260 (VoxCPMConfig), src/voxcpm/modules/minicpm4/config.py@300e4260, src/voxcpm/modules/audiovae/audio_vae_v2.py@300e4260 (AudioVAEConfig);

/// <summary>
/// A VoxCPM2 checkpoint's <c>config.json</c>, read the way the publisher's own pydantic models read it - the same
/// fields, the same defaults for the fields a file leaves out - and checked for everything the managed exporter
/// does not build, so that a model it cannot export faithfully is refused before a weight is read.
/// </summary>
/// <remarks>
/// <para>
/// THE FOUR TRANSFORMER STACKS ARE ONE CLASS. The text-semantic language model (<c>base_lm</c>), the residual
/// acoustic language model (<c>residual_lm</c>), the local encoder and the local diffusion transformer are all
/// <c>MiniCPMModel</c>, and each is a deep copy of <c>lm_config</c> with a few fields overridden
/// (<c>voxcpm2.py:182-224</c>), so every stack inherits the language model's key-value head count, its
/// normalization epsilon, its rotary embedding and its <c>use_mup</c>. The residual model keeps the language
/// model's widths and takes its depth from <c>residual_lm_num_layers</c>; the encoder and the diffusion
/// transformer take their widths, depth, head count and head width from their own sections.
/// </para>
/// <para>
/// WHAT IS REFUSED, each because the graphs would compute something else: an <c>architecture</c> other than
/// <c>voxcpm2</c> (the 1.x models are other classes), <c>use_mup</c> (its embedding and residual scaling are
/// not built), a rotary scaling type other than <c>longrope</c>, factor lists of the wrong length, a diffusion
/// transformer in mean mode, an audio VAE with a noise block, a conditioning output layer or a conditioning type
/// other than scale-and-bias, and a feature width that is not the VAE's latent width.
/// </para>
/// </remarks>
internal sealed class VoxCpm2Config
{
    /// <summary>The only <c>architecture</c> this exporter reads.</summary>
    internal const string Architecture = "voxcpm2";

    /// <summary>The only rotary scaling type the publisher's code implements, whatever the file says.</summary>
    internal const string RopeScalingType = "longrope";

    private VoxCpm2Config()
    {
    }

    /// <summary>The vocabulary size of the text embedding.</summary>
    internal int VocabSize { get; private set; }

    /// <summary>The token the publisher's code appends to the text before audio begins: <c>&lt;|audio_start|&gt;</c>.</summary>
    internal int AudioStartToken => 101;

    /// <summary>The language model's beginning-of-sequence id, as the file states it (never fed at inference).</summary>
    internal int BosTokenId { get; private set; }

    /// <summary>The language model's end-of-sequence id, as the file states it (never fed at inference).</summary>
    internal int EosTokenId { get; private set; }

    /// <summary>How many latent frames one autoregressive step writes.</summary>
    internal int PatchSize { get; private set; }

    /// <summary>The width of one latent frame, which is the audio VAE's latent width.</summary>
    internal int FeatureDim { get; private set; }

    /// <summary>The width of the scalar quantizer between the two language models.</summary>
    internal int FsqLatentDim { get; private set; }

    /// <summary>The number of levels on each side of nought the scalar quantizer rounds to.</summary>
    internal int FsqScale { get; private set; }

    /// <summary>The longest sequence the language models' key-value caches hold.</summary>
    internal int MaxLength { get; private set; }

    /// <summary>The text-semantic language model.</summary>
    internal VoxCpm2StackConfig BaseLm { get; private set; }

    /// <summary>The residual acoustic language model.</summary>
    internal VoxCpm2StackConfig ResidualLm { get; private set; }

    /// <summary>The local encoder's transformer.</summary>
    internal VoxCpm2StackConfig LocalEncoder { get; private set; }

    /// <summary>The local diffusion transformer.</summary>
    internal VoxCpm2StackConfig LocalDit { get; private set; }

    /// <summary>The rotary embedding every stack that has one shares.</summary>
    internal VoxCpm2RopeConfig Rope { get; private set; }

    /// <summary>The audio VAE.</summary>
    internal VoxCpm2AudioVaeConfig AudioVae { get; private set; }

    /// <summary>The number of rotary positions the local encoder uses: its class token and one patch.</summary>
    internal int LocalEncoderPositions => PatchSize + 1;

    /// <summary>
    /// The number of positions the local diffusion transformer attends over: two conditioning tokens, the time
    /// token, the previous patch and the noisy patch.
    /// </summary>
    internal int LocalDitPositions => 2 + 1 + (2 * PatchSize);

    /// <summary>
    /// Reads a configuration.
    /// </summary>
    /// <param name="json">The text of <c>config.json</c>.</param>
    /// <param name="source">The file, for the messages.</param>
    /// <returns>The configuration.</returns>
    /// <exception cref="CheckpointFormatException">The text is not a VoxCPM2 configuration.</exception>
    /// <exception cref="NotSupportedException">The model uses something the exporter does not build.</exception>
    internal static VoxCpm2Config Parse(string json, string source)
    {
        if (json == null)
        {
            throw new ArgumentNullException(nameof(json));
        }

        JsonDocument document;
        try
        {
            document = JsonDocument.Parse(json);
        }
        catch (JsonException exception)
        {
            throw new CheckpointFormatException("The configuration " + source + " is not valid JSON: " +
                exception.Message, exception);
        }

        using (document)
        {
            JsonElement root = document.RootElement;
            if (root.ValueKind != JsonValueKind.Object)
            {
                throw new CheckpointFormatException("The configuration " + source + " is not a JSON object.");
            }

            string architecture = OptionalString(root, "architecture", source);
            if (!string.Equals(architecture, Architecture, StringComparison.Ordinal))
            {
                throw new CheckpointFormatException("The configuration " + source + " names the architecture " +
                    (architecture == null ? "nothing" : "\"" + architecture + "\"") + "; the VoxCpm2 route exports " +
                    "a model whose config.json says \"architecture\": \"voxcpm2\" and nothing else.");
            }

            var config = new VoxCpm2Config();
            JsonElement lm = RequiredObject(root, "lm_config", source);
            config.ReadLanguageModel(root, lm, source);
            config.ReadLocalStacks(root, lm, source);
            config.AudioVae = VoxCpm2AudioVaeConfig.Parse(root, source);

            if (config.FeatureDim != config.AudioVae.LatentDim)
            {
                throw new NotSupportedException("The configuration " + source + " has a feat_dim of " +
                    config.FeatureDim.ToString(CultureInfo.InvariantCulture) + " and an audio VAE whose latent_dim is " +
                    config.AudioVae.LatentDim.ToString(CultureInfo.InvariantCulture) + "; the generated latents are " +
                    "the VAE's input, so the two must agree.");
            }

            return config;
        }
    }

    private void ReadLanguageModel(JsonElement root, JsonElement lm, string source)
    {
        string where = source + " lm_config";
        if (OptionalBool(lm, "use_mup", true, where))
        {
            throw new NotSupportedException("The configuration " + source + " sets lm_config.use_mup (or leaves it " +
                "at its default of true), which scales the embeddings and every residual branch; the VoxCpm2 route " +
                "builds the unscaled model VoxCPM2 publishes, with use_mup false.");
        }

        VocabSize = RequiredInt(lm, "vocab_size", where);
        if (VocabSize <= 0)
        {
            throw new CheckpointFormatException("The configuration " + where + " has a vocab_size of " +
                VocabSize.ToString(CultureInfo.InvariantCulture) + "; the text-semantic model has an embedding.");
        }

        BosTokenId = RequiredInt(lm, "bos_token_id", where);
        EosTokenId = RequiredInt(lm, "eos_token_id", where);
        if (OptionalBool(lm, "no_rope", false, where))
        {
            throw new NotSupportedException("The configuration " + where + " sets no_rope on the text-semantic " +
                "model, which VoxCPM2 never does; it is refused rather than guessed at.");
        }

        int hidden = RequiredInt(lm, "hidden_size", where);
        int intermediate = RequiredInt(lm, "intermediate_size", where);
        int layers = RequiredInt(lm, "num_hidden_layers", where);
        int heads = RequiredInt(lm, "num_attention_heads", where);
        int keyValueHeads = RequiredInt(lm, "num_key_value_heads", where);
        int? kvChannels = OptionalInt(lm, "kv_channels", where);
        float epsilon = (float)RequiredDouble(lm, "rms_norm_eps", where);
        Rope = VoxCpm2RopeConfig.Parse(lm, where);

        int headDim = kvChannels ?? HeadDimFrom(hidden, heads, where);
        if (Rope.ShortFactor.Count * 2 != headDim)
        {
            throw new CheckpointFormatException("The configuration " + where + " lists " +
                Rope.ShortFactor.Count.ToString(CultureInfo.InvariantCulture) + " rotary scaling factors for a head " +
                headDim.ToString(CultureInfo.InvariantCulture) + " wide; the rotary embedding needs one factor for " +
                "each pair of a head's values.");
        }

        BaseLm = VoxCpm2StackConfig.Create("base_lm", hidden, intermediate, layers, heads, keyValueHeads, headDim,
            epsilon, true, true, where);

        PatchSize = OptionalInt(root, "patch_size", source) ?? 4;
        FeatureDim = OptionalInt(root, "feat_dim", source) ?? 64;
        FsqLatentDim = OptionalInt(root, "scalar_quantization_latent_dim", source) ?? 512;
        FsqScale = OptionalInt(root, "scalar_quantization_scale", source) ?? 9;
        MaxLength = OptionalInt(root, "max_length", source) ?? 8192;
        RequirePositive(PatchSize, "patch_size", source);
        RequirePositive(FeatureDim, "feat_dim", source);
        RequirePositive(FsqLatentDim, "scalar_quantization_latent_dim", source);
        RequirePositive(MaxLength, "max_length", source);
        if (FsqScale <= 0 || FsqScale > (1 << 20))
        {
            throw new CheckpointFormatException("The configuration " + source + " has a scalar_quantization_scale of " +
                FsqScale.ToString(CultureInfo.InvariantCulture) + "; it is a small positive number of levels.");
        }

        int residualLayers = OptionalInt(root, "residual_lm_num_layers", source) ?? 8;
        bool residualNoRope = OptionalBool(root, "residual_lm_no_rope", false, source);
        ResidualLm = VoxCpm2StackConfig.Create("residual_lm", hidden, intermediate, residualLayers, heads,
            keyValueHeads, headDim, epsilon, !residualNoRope, true, source + " residual_lm");
    }

    private void ReadLocalStacks(JsonElement root, JsonElement lm, string source)
    {
        int keyValueHeads = BaseLm.KeyValueHeads;
        float epsilon = BaseLm.Epsilon;

        JsonElement encoder = RequiredObject(root, "encoder_config", source);
        LocalEncoder = ReadLocal("feat_encoder.encoder", encoder, keyValueHeads, epsilon, source + " encoder_config", 4);

        JsonElement dit = RequiredObject(root, "dit_config", source);
        string ditSource = source + " dit_config";
        if (OptionalBool(dit, "dit_mean_mode", false, ditSource))
        {
            throw new NotSupportedException("The configuration " + ditSource + " sets dit_mean_mode, which feeds the " +
                "diffusion transformer a second time step; the VoxCpm2 route builds the transformer VoxCPM2 " +
                "publishes, whose second time step is always nought.");
        }

        LocalDit = ReadLocal("feat_decoder.estimator.decoder", dit, keyValueHeads, epsilon, ditSource, 4);
    }

    private VoxCpm2StackConfig ReadLocal(string name, JsonElement section, int keyValueHeads, float epsilon,
        string where, int defaultLayers)
    {
        int hidden = OptionalInt(section, "hidden_dim", where) ?? 1024;
        int ffn = OptionalInt(section, "ffn_dim", where) ?? 4096;
        int heads = OptionalInt(section, "num_heads", where) ?? 16;
        int layers = OptionalInt(section, "num_layers", where) ?? defaultLayers;
        int headDim = OptionalInt(section, "kv_channels", where) ?? HeadDimFrom(hidden, heads, where);
        if (Rope.ShortFactor.Count * 2 != headDim)
        {
            throw new CheckpointFormatException("The configuration " + where + " has a head " +
                headDim.ToString(CultureInfo.InvariantCulture) + " wide and the language model's " +
                Rope.ShortFactor.Count.ToString(CultureInfo.InvariantCulture) + " rotary scaling factors, which the " +
                "stack inherits; the two do not fit together.");
        }

        return VoxCpm2StackConfig.Create(name, hidden, ffn, layers, heads, keyValueHeads, headDim, epsilon, true,
            false, where);
    }

    private static int HeadDimFrom(int hidden, int heads, string where)
    {
        if (heads <= 0 || hidden % heads != 0)
        {
            throw new CheckpointFormatException("The configuration " + where + " states no kv_channels and a width of " +
                hidden.ToString(CultureInfo.InvariantCulture) + " that does not divide into " +
                heads.ToString(CultureInfo.InvariantCulture) + " heads.");
        }

        return hidden / heads;
    }

    internal static void RequirePositive(int value, string name, string source)
    {
        if (value <= 0)
        {
            throw new CheckpointFormatException("The configuration " + source + " has a " + name + " of " +
                value.ToString(CultureInfo.InvariantCulture) + "; it must be positive.");
        }
    }

    internal static JsonElement RequiredObject(JsonElement parent, string name, string source)
    {
        if (!parent.TryGetProperty(name, out JsonElement value) || value.ValueKind != JsonValueKind.Object)
        {
            throw new CheckpointFormatException("The configuration " + source + " has no \"" + name + "\" object.");
        }

        return value;
    }

    internal static string OptionalString(JsonElement parent, string name, string source)
    {
        if (!parent.TryGetProperty(name, out JsonElement value) || value.ValueKind == JsonValueKind.Null)
        {
            return null;
        }

        if (value.ValueKind != JsonValueKind.String)
        {
            throw new CheckpointFormatException("The configuration " + source + " has a \"" + name +
                "\" that is not a string.");
        }

        return value.GetString();
    }

    internal static bool OptionalBool(JsonElement parent, string name, bool fallback, string source)
    {
        if (!parent.TryGetProperty(name, out JsonElement value) || value.ValueKind == JsonValueKind.Null)
        {
            return fallback;
        }

        if (value.ValueKind == JsonValueKind.True)
        {
            return true;
        }

        if (value.ValueKind == JsonValueKind.False)
        {
            return false;
        }

        throw new CheckpointFormatException("The configuration " + source + " has a \"" + name +
            "\" that is not true or false.");
    }

    internal static int RequiredInt(JsonElement parent, string name, string source)
    {
        return OptionalInt(parent, name, source)
            ?? throw new CheckpointFormatException("The configuration " + source + " has no \"" + name + "\".");
    }

    internal static int? OptionalInt(JsonElement parent, string name, string source)
    {
        if (!parent.TryGetProperty(name, out JsonElement value) || value.ValueKind == JsonValueKind.Null)
        {
            return null;
        }

        if (value.ValueKind != JsonValueKind.Number || !value.TryGetInt32(out int number))
        {
            throw new CheckpointFormatException("The configuration " + source + " has a \"" + name +
                "\" that is not a whole number.");
        }

        return number;
    }

    internal static double RequiredDouble(JsonElement parent, string name, string source)
    {
        if (!parent.TryGetProperty(name, out JsonElement value) || value.ValueKind != JsonValueKind.Number)
        {
            throw new CheckpointFormatException("The configuration " + source + " has no number \"" + name + "\".");
        }

        return value.GetDouble();
    }

    internal static IReadOnlyList<int> IntList(JsonElement parent, string name, IReadOnlyList<int> fallback,
        string source)
    {
        if (!parent.TryGetProperty(name, out JsonElement value) || value.ValueKind == JsonValueKind.Null)
        {
            return fallback;
        }

        if (value.ValueKind != JsonValueKind.Array)
        {
            throw new CheckpointFormatException("The configuration " + source + " has a \"" + name +
                "\" that is not a list.");
        }

        var list = new List<int>();
        foreach (JsonElement item in value.EnumerateArray())
        {
            if (item.ValueKind != JsonValueKind.Number || !item.TryGetInt32(out int number))
            {
                throw new CheckpointFormatException("The configuration " + source + " lists a \"" + name +
                    "\" entry that is not a whole number.");
            }

            list.Add(number);
        }

        return list;
    }

    internal static IReadOnlyList<double> DoubleList(JsonElement parent, string name, string source)
    {
        if (!parent.TryGetProperty(name, out JsonElement value) || value.ValueKind != JsonValueKind.Array)
        {
            throw new CheckpointFormatException("The configuration " + source + " has no list \"" + name + "\".");
        }

        var list = new List<double>();
        foreach (JsonElement item in value.EnumerateArray())
        {
            if (item.ValueKind != JsonValueKind.Number)
            {
                throw new CheckpointFormatException("The configuration " + source + " lists a \"" + name +
                    "\" entry that is not a number.");
            }

            list.Add(item.GetDouble());
        }

        return list;
    }
}

/// <summary>
/// One <c>MiniCPMModel</c> stack: its widths, its depth, its heads, its normalization epsilon and whether it has a
/// rotary embedding, a causal mask and a key-value cache.
/// </summary>
internal sealed class VoxCpm2StackConfig
{
    private VoxCpm2StackConfig()
    {
    }

    /// <summary>The module the stack's tensors are named under, for example <c>base_lm</c>.</summary>
    internal string Module { get; private set; }

    /// <summary>The width of the residual stream.</summary>
    internal int HiddenSize { get; private set; }

    /// <summary>The width of the gated feed-forward block.</summary>
    internal int IntermediateSize { get; private set; }

    /// <summary>The number of decoder layers.</summary>
    internal int Layers { get; private set; }

    /// <summary>The number of query heads.</summary>
    internal int Heads { get; private set; }

    /// <summary>The number of key-value heads; query head <c>h</c> reads key-value head <c>h / (Heads / KeyValueHeads)</c>.</summary>
    internal int KeyValueHeads { get; private set; }

    /// <summary>The width of one head.</summary>
    internal int HeadDim { get; private set; }

    /// <summary>The normalization epsilon.</summary>
    internal float Epsilon { get; private set; }

    /// <summary>Whether the stack turns its queries and keys with the rotary embedding.</summary>
    internal bool Rope { get; private set; }

    /// <summary>Whether the stack is a causal language model with a key-value cache, rather than a bidirectional one.</summary>
    internal bool Causal { get; private set; }

    /// <summary>The width of all query heads together.</summary>
    internal int QueryWidth => Heads * HeadDim;

    /// <summary>The width of all key (or value) heads together.</summary>
    internal int KeyValueWidth => KeyValueHeads * HeadDim;

    /// <summary>The prefix of one layer's tensors.</summary>
    /// <param name="layer">The layer.</param>
    /// <returns>For example <c>base_lm.layers.3</c>.</returns>
    internal string LayerPrefix(int layer) => Module + ".layers." + layer.ToString(CultureInfo.InvariantCulture);

    /// <summary>The name of the final normalization's weight.</summary>
    internal string NormName => Module + ".norm.weight";

    internal static VoxCpm2StackConfig Create(string module, int hidden, int intermediate, int layers, int heads,
        int keyValueHeads, int headDim, float epsilon, bool rope, bool causal, string where)
    {
        VoxCpm2Config.RequirePositive(hidden, "hidden size", where);
        VoxCpm2Config.RequirePositive(intermediate, "feed-forward width", where);
        VoxCpm2Config.RequirePositive(layers, "layer count", where);
        VoxCpm2Config.RequirePositive(heads, "head count", where);
        VoxCpm2Config.RequirePositive(keyValueHeads, "key-value head count", where);
        VoxCpm2Config.RequirePositive(headDim, "head width", where);
        if (heads % keyValueHeads != 0)
        {
            throw new CheckpointFormatException("The configuration " + where + " has " +
                heads.ToString(CultureInfo.InvariantCulture) + " query heads and " +
                keyValueHeads.ToString(CultureInfo.InvariantCulture) + " key-value heads; the first must be a " +
                "multiple of the second.");
        }

        if (headDim % 2 != 0)
        {
            throw new CheckpointFormatException("The configuration " + where + " has a head " +
                headDim.ToString(CultureInfo.InvariantCulture) + " wide; the rotary embedding turns pairs.");
        }

        if (!(epsilon > 0f) || float.IsInfinity(epsilon))
        {
            throw new CheckpointFormatException("The configuration " + where + " has an rms_norm_eps that is not " +
                "a small positive number.");
        }

        return new VoxCpm2StackConfig
        {
            Module = module,
            HiddenSize = hidden,
            IntermediateSize = intermediate,
            Layers = layers,
            Heads = heads,
            KeyValueHeads = keyValueHeads,
            HeadDim = headDim,
            Epsilon = epsilon,
            Rope = rope,
            Causal = causal
        };
    }
}

/// <summary>
/// The rotary embedding of <c>MiniCPMLongRoPE</c>: the base, the per-frequency scaling factors and the two lengths
/// that choose between them and set the amplitude.
/// </summary>
internal sealed class VoxCpm2RopeConfig
{
    private VoxCpm2RopeConfig()
    {
    }

    /// <summary>The base of the frequencies, <c>rope_theta</c>.</summary>
    internal double Theta { get; private set; }

    /// <summary>The factors used when the cache is no longer than the original length.</summary>
    internal IReadOnlyList<double> ShortFactor { get; private set; }

    /// <summary>The factors used when the cache is longer than the original length.</summary>
    internal IReadOnlyList<double> LongFactor { get; private set; }

    /// <summary>The length the publisher's code builds its cache for, <c>max_position_embeddings</c>.</summary>
    internal int MaxPositionEmbeddings { get; private set; }

    /// <summary>The length the factors were fitted for, <c>original_max_position_embeddings</c>.</summary>
    internal int OriginalMaxPositionEmbeddings { get; private set; }

    /// <summary>
    /// Whether the long factors apply: the publisher's code builds its cache for <see cref="MaxPositionEmbeddings"/>
    /// positions and takes the long factors only when that is more than the original length.
    /// </summary>
    internal bool UsesLongFactor => MaxPositionEmbeddings > OriginalMaxPositionEmbeddings;

    /// <summary>The factors that apply.</summary>
    internal IReadOnlyList<double> Factors => UsesLongFactor ? LongFactor : ShortFactor;

    /// <summary>
    /// The amplitude both caches are multiplied by: <c>sqrt(1 + ln(max / original) / ln(original))</c>, which is
    /// exactly one when the two lengths are equal.
    /// </summary>
    internal double ScalingFactor =>
        Math.Sqrt(1 + (Math.Log((double)MaxPositionEmbeddings / OriginalMaxPositionEmbeddings) /
            Math.Log(OriginalMaxPositionEmbeddings)));

    internal static VoxCpm2RopeConfig Parse(JsonElement lm, string where)
    {
        JsonElement scaling = VoxCpm2Config.RequiredObject(lm, "rope_scaling", where);
        string type = VoxCpm2Config.OptionalString(scaling, "type", where + " rope_scaling");
        if (!string.Equals(type, VoxCpm2Config.RopeScalingType, StringComparison.Ordinal))
        {
            throw new NotSupportedException("The configuration " + where + " names the rotary scaling type " +
                (type == null ? "nothing" : "\"" + type + "\"") + "; the VoxCpm2 route builds MiniCPM's LongRoPE, " +
                "type \"longrope\".");
        }

        var rope = new VoxCpm2RopeConfig
        {
            Theta = VoxCpm2Config.RequiredDouble(lm, "rope_theta", where),
            ShortFactor = VoxCpm2Config.DoubleList(scaling, "short_factor", where + " rope_scaling"),
            LongFactor = VoxCpm2Config.DoubleList(scaling, "long_factor", where + " rope_scaling"),
            MaxPositionEmbeddings = VoxCpm2Config.RequiredInt(lm, "max_position_embeddings", where),
            OriginalMaxPositionEmbeddings = VoxCpm2Config.RequiredInt(scaling, "original_max_position_embeddings",
                where + " rope_scaling")
        };

        if (rope.ShortFactor.Count != rope.LongFactor.Count)
        {
            throw new CheckpointFormatException("The configuration " + where + " lists " +
                rope.ShortFactor.Count.ToString(CultureInfo.InvariantCulture) + " short and " +
                rope.LongFactor.Count.ToString(CultureInfo.InvariantCulture) + " long rotary factors.");
        }

        foreach (double factor in rope.ShortFactor)
        {
            RequireFactor(factor, where);
        }

        foreach (double factor in rope.LongFactor)
        {
            RequireFactor(factor, where);
        }

        if (!(rope.Theta > 1) || double.IsInfinity(rope.Theta))
        {
            throw new CheckpointFormatException("The configuration " + where + " has a rope_theta that is not a " +
                "base greater than one.");
        }

        VoxCpm2Config.RequirePositive(rope.MaxPositionEmbeddings, "max_position_embeddings", where);
        if (rope.OriginalMaxPositionEmbeddings <= 1)
        {
            throw new CheckpointFormatException("The configuration " + where + " has an " +
                "original_max_position_embeddings of " +
                rope.OriginalMaxPositionEmbeddings.ToString(CultureInfo.InvariantCulture) + ".");
        }

        return rope;
    }

    private static void RequireFactor(double factor, string where)
    {
        if (!(factor > 0) || double.IsInfinity(factor))
        {
            throw new CheckpointFormatException("The configuration " + where + " lists a rotary scaling factor " +
                "that is not a positive number.");
        }
    }
}

/// <summary>
/// The audio VAE's configuration, <c>AudioVAEConfig</c> of <c>audio_vae_v2.py</c>, with its defaults for the
/// fields <c>config.json</c> leaves out.
/// </summary>
internal sealed class VoxCpm2AudioVaeConfig
{
    private static readonly int[] DefaultEncoderRates = { 2, 5, 8, 8 };
    private static readonly int[] DefaultDecoderRates = { 8, 6, 5, 2, 2, 2 };
    private static readonly int[] DefaultBoundaries = { 20000, 30000, 40000 };

    private VoxCpm2AudioVaeConfig()
    {
    }

    /// <summary>The encoder's first width.</summary>
    internal int EncoderDim { get; private set; }

    /// <summary>The encoder's strides.</summary>
    internal IReadOnlyList<int> EncoderRates { get; private set; }

    /// <summary>The latent width.</summary>
    internal int LatentDim { get; private set; }

    /// <summary>The decoder's first width.</summary>
    internal int DecoderDim { get; private set; }

    /// <summary>The decoder's strides.</summary>
    internal IReadOnlyList<int> DecoderRates { get; private set; }

    /// <summary>Whether the convolutions are depthwise where the publisher's code makes them so.</summary>
    internal bool Depthwise { get; private set; }

    /// <summary>The rate the encoder reads.</summary>
    internal int SampleRate { get; private set; }

    /// <summary>The rate the decoder writes, which is also the rate it is conditioned on.</summary>
    internal int OutSampleRate { get; private set; }

    /// <summary>The sample-rate bucket boundaries, or <see langword="null"/> when the decoder is not conditioned.</summary>
    internal IReadOnlyList<int> SrBinBoundaries { get; private set; }

    /// <summary>The conditioning type: <c>scale_bias</c> or <c>scale_bias_init</c>, which compute the same thing.</summary>
    internal string CondType { get; private set; }

    /// <summary>How many output samples one latent frame becomes: the product of the decoder's strides.</summary>
    internal int DecodeChunkSize
    {
        get
        {
            int product = 1;
            foreach (int rate in DecoderRates)
            {
                product = checked(product * rate);
            }

            return product;
        }
    }

    /// <summary>
    /// The conditioning bucket the decoder uses: <c>torch.bucketize(out_sample_rate, boundaries)</c> with
    /// <c>right=False</c>, which is the number of boundaries strictly below the rate.
    /// </summary>
    internal int SampleRateIndex
    {
        get
        {
            if (SrBinBoundaries == null)
            {
                return -1;
            }

            int index = 0;
            foreach (int boundary in SrBinBoundaries)
            {
                if (boundary < OutSampleRate)
                {
                    index++;
                }
            }

            return index;
        }
    }

    internal static VoxCpm2AudioVaeConfig Parse(JsonElement root, string source)
    {
        string where = source + " audio_vae_config";
        JsonElement section = default;
        bool present = root.TryGetProperty("audio_vae_config", out section) && section.ValueKind == JsonValueKind.Object;
        if (root.TryGetProperty("audio_vae_config", out JsonElement raw) && raw.ValueKind != JsonValueKind.Object
            && raw.ValueKind != JsonValueKind.Null)
        {
            throw new CheckpointFormatException("The configuration " + where + " is not an object.");
        }

        var config = new VoxCpm2AudioVaeConfig
        {
            EncoderDim = present ? VoxCpm2Config.OptionalInt(section, "encoder_dim", where) ?? 128 : 128,
            EncoderRates = present ? VoxCpm2Config.IntList(section, "encoder_rates", DefaultEncoderRates, where)
                : DefaultEncoderRates,
            LatentDim = present ? VoxCpm2Config.OptionalInt(section, "latent_dim", where) ?? 64 : 64,
            DecoderDim = present ? VoxCpm2Config.OptionalInt(section, "decoder_dim", where) ?? 2048 : 2048,
            DecoderRates = present ? VoxCpm2Config.IntList(section, "decoder_rates", DefaultDecoderRates, where)
                : DefaultDecoderRates,
            Depthwise = !present || VoxCpm2Config.OptionalBool(section, "depthwise", true, where),
            SampleRate = present ? VoxCpm2Config.OptionalInt(section, "sample_rate", where) ?? 16000 : 16000,
            OutSampleRate = present ? VoxCpm2Config.OptionalInt(section, "out_sample_rate", where) ?? 48000 : 48000,
            CondType = (present ? VoxCpm2Config.OptionalString(section, "cond_type", where) : null) ?? "scale_bias"
        };

        if (present && section.TryGetProperty("sr_bin_boundaries", out JsonElement boundaries)
            && boundaries.ValueKind == JsonValueKind.Null)
        {
            config.SrBinBoundaries = null;
        }
        else
        {
            config.SrBinBoundaries = present
                ? VoxCpm2Config.IntList(section, "sr_bin_boundaries", DefaultBoundaries, where)
                : DefaultBoundaries;
        }

        if (present && VoxCpm2Config.OptionalBool(section, "use_noise_block", false, where))
        {
            throw new NotSupportedException("The configuration " + where + " sets use_noise_block, which draws " +
                "noise inside the decoder; the VoxCpm2 route builds the deterministic decoder VoxCPM2 publishes.");
        }

        if (present && VoxCpm2Config.OptionalBool(section, "cond_out_layer", false, where))
        {
            throw new NotSupportedException("The configuration " + where + " sets cond_out_layer, which the " +
                "VoxCpm2 route does not build.");
        }

        if (!string.Equals(config.CondType, "scale_bias", StringComparison.Ordinal)
            && !string.Equals(config.CondType, "scale_bias_init", StringComparison.Ordinal))
        {
            throw new NotSupportedException("The configuration " + where + " names the conditioning type \"" +
                config.CondType + "\"; the VoxCpm2 route builds scale_bias (and scale_bias_init, which computes " +
                "the same thing).");
        }

        VoxCpm2Config.RequirePositive(config.EncoderDim, "encoder_dim", where);
        VoxCpm2Config.RequirePositive(config.LatentDim, "latent_dim", where);
        VoxCpm2Config.RequirePositive(config.DecoderDim, "decoder_dim", where);
        VoxCpm2Config.RequirePositive(config.OutSampleRate, "out_sample_rate", where);
        if (config.DecoderRates.Count == 0 || config.EncoderRates.Count == 0)
        {
            throw new CheckpointFormatException("The configuration " + where + " lists no strides.");
        }

        foreach (int rate in config.DecoderRates)
        {
            VoxCpm2Config.RequirePositive(rate, "decoder stride", where);
        }

        foreach (int rate in config.EncoderRates)
        {
            VoxCpm2Config.RequirePositive(rate, "encoder stride", where);
        }

        if (config.DecoderDim % (1 << config.DecoderRates.Count) != 0)
        {
            throw new CheckpointFormatException("The configuration " + where + " has a decoder_dim of " +
                config.DecoderDim.ToString(CultureInfo.InvariantCulture) + ", which does not halve " +
                config.DecoderRates.Count.ToString(CultureInfo.InvariantCulture) + " times.");
        }

        return config;
    }
}
