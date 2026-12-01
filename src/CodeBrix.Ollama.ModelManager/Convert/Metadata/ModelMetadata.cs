using System;
using System.Collections.Generic;
using System.IO;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;

namespace CodeBrix.Ollama.ModelManager; //was previously: gguf-py/gguf/metadata.py@b10221, gguf-py/gguf/metadata.py@b12891;

/// <summary>
/// The <c>general.*</c> metadata a conversion records: who made the model, what it is called, what size it is
/// and what licence it carries.
/// </summary>
/// <remarks>
/// <para>
/// The values come from three places, in this order: the model card's YAML front matter, the
/// <c>_name_or_path</c> in <c>config.json</c> when it looks like a model identifier rather than a path, and
/// finally the model identifier the caller supplied - which is the checkpoint directory's own name unless
/// something better is known. The first place to fill a field wins.
/// </para>
/// <para>
/// The base models and datasets a card may name are NOT read. They need nested structures that the front-matter
/// subset in <see cref="ModelCard"/> does not cover, so the keys they would write are not written, and a card
/// carrying them converts without them.
/// </para>
/// </remarks>
internal sealed class ModelMetadata
{
    /// <summary>The file the recommended sampler settings are read from.</summary>
    internal const string GenerationConfigFileName = "generation_config.json";

    /// <summary>The recommended sampler sequence, or <see langword="null"/>.</summary>
    internal string SamplingSequence { get; set; }

    /// <summary>The recommended top-k, or <see langword="null"/>.</summary>
    internal int? SamplingTopK { get; set; }

    /// <summary>The recommended top-p, or <see langword="null"/>.</summary>
    internal float? SamplingTopP { get; set; }

    /// <summary>The recommended min-p, or <see langword="null"/>.</summary>
    internal float? SamplingMinP { get; set; }

    /// <summary>The recommended XTC probability, or <see langword="null"/>.</summary>
    internal float? SamplingXtcProbability { get; set; }

    /// <summary>The recommended XTC threshold, or <see langword="null"/>.</summary>
    internal float? SamplingXtcThreshold { get; set; }

    /// <summary>The recommended temperature, or <see langword="null"/>.</summary>
    internal float? SamplingTemp { get; set; }

    /// <summary>The recommended repetition-penalty window, or <see langword="null"/>.</summary>
    internal int? SamplingPenaltyLastN { get; set; }

    /// <summary>The recommended repetition penalty, or <see langword="null"/>.</summary>
    internal float? SamplingPenaltyRepeat { get; set; }

    /// <summary>The recommended mirostat mode, or <see langword="null"/>.</summary>
    internal int? SamplingMirostat { get; set; }

    /// <summary>The recommended mirostat tau, or <see langword="null"/>.</summary>
    internal float? SamplingMirostatTau { get; set; }

    /// <summary>The recommended mirostat eta, or <see langword="null"/>.</summary>
    internal float? SamplingMirostatEta { get; set; }

    /// <summary>The model's display name.</summary>
    internal string Name { get; set; }

    /// <summary>Who wrote the model.</summary>
    internal string Author { get; set; }

    /// <summary>The model's version.</summary>
    internal string Version { get; set; }

    /// <summary>The organization that published the model.</summary>
    internal string Organization { get; set; }

    /// <summary>The finetune the model is.</summary>
    internal string Finetune { get; set; }

    /// <summary>The name the model shares with its siblings.</summary>
    internal string Basename { get; set; }

    /// <summary>A sentence about the model.</summary>
    internal string Description { get; set; }

    /// <summary>Who quantized the model.</summary>
    internal string QuantizedBy { get; set; }

    /// <summary>The parameter-count class, for example <c>7B</c>.</summary>
    internal string SizeLabel { get; set; }

    /// <summary>The licence identifier.</summary>
    internal string License { get; set; }

    /// <summary>The licence's name, when it has one beyond the identifier.</summary>
    internal string LicenseName { get; set; }

    /// <summary>A link to the licence.</summary>
    internal string LicenseLink { get; set; }

    /// <summary>The source model's page.</summary>
    internal string SourceUrl { get; set; }

    /// <summary>The source model's digital object identifier.</summary>
    internal string SourceDoi { get; set; }

    /// <summary>The source model's universally unique identifier.</summary>
    internal string SourceUuid { get; set; }

    /// <summary>The source model's repository.</summary>
    internal string SourceRepoUrl { get; set; }

    /// <summary>The tags the card carries, followed by its pipeline tag.</summary>
    internal List<string> Tags { get; set; }

    /// <summary>The languages the card names.</summary>
    internal List<string> Languages { get; set; }

    /// <summary>Applies the heuristics that fill the metadata, in the order the converter applies them.</summary>
    /// <param name="card">The model card, empty when there is none.</param>
    /// <param name="config">The checkpoint's configuration.</param>
    /// <param name="modelId">The model identifier the caller supplied.</param>
    /// <param name="totalParameters">The model's parameter count.</param>
    /// <returns>The metadata.</returns>
    internal static ModelMetadata Load(ModelCard card, HuggingFaceConfig config, string modelId,
        long totalParameters)
    {
        var metadata = new ModelMetadata();
        metadata.ApplyModelCard(card);
        metadata.ApplyNameOrPath(config, totalParameters);
        metadata.ApplyModelId(modelId, totalParameters);
        return metadata;
    }

    /// <summary>
    /// Reads the recommended sampler settings out of a checkpoint's <c>generation_config.json</c>, the way the
    /// engine's newer converter does. A file that is absent, or is not a JSON object, sets nothing.
    /// </summary>
    /// <param name="directory">The checkpoint directory.</param>
    /// <param name="cancellationToken">A token that cancels the read.</param>
    /// <returns>A task that completes when the settings have been read.</returns>
    /// <remarks>
    /// Only a road that ports a version of the engine's converter that writes the <c>general.sampling.*</c> keys
    /// calls this; the llama road ports one that predates them and leaves them unset, so its output is unchanged.
    /// A value of the wrong JSON kind is skipped rather than written, where the engine's converter would stop
    /// with an error writing it.
    /// </remarks>
    internal async Task ApplyGenerationConfigAsync(string directory, CancellationToken cancellationToken)
    {
        string path = Path.Combine(directory, GenerationConfigFileName);
        if (!File.Exists(path))
        {
            return;
        }

        byte[] content = await File.ReadAllBytesAsync(path, cancellationToken).ConfigureAwait(false);
        JsonDocument document;
        try
        {
            document = JsonDocument.Parse(content);
        }
        catch (JsonException)
        {
            // Not every model has a valid generation configuration, and the engine's converter reads one that
            // does not parse as no settings at all.
            return;
        }

        using (document)
        {
            JsonElement root = document.RootElement;
            if (root.ValueKind != JsonValueKind.Object)
            {
                return;
            }

            if (root.TryGetProperty("sequence", out JsonElement sequence) && sequence.ValueKind == JsonValueKind.String)
            {
                SamplingSequence = sequence.GetString();
            }

            SamplingTopK = ReadInt32(root, "top_k") ?? SamplingTopK;
            SamplingTopP = ReadSingle(root, "top_p") ?? SamplingTopP;
            SamplingMinP = ReadSingle(root, "min_p") ?? SamplingMinP;
            SamplingXtcProbability = ReadSingle(root, "xtc_probability") ?? SamplingXtcProbability;
            SamplingXtcThreshold = ReadSingle(root, "xtc_threshold") ?? SamplingXtcThreshold;
            SamplingTemp = ReadSingle(root, "temperature") ?? SamplingTemp;
            SamplingPenaltyLastN = ReadInt32(root, "penalty_last_n") ?? SamplingPenaltyLastN;

            // The engine's own name wins when both are present, even when its value is null.
            SamplingPenaltyRepeat = root.TryGetProperty("penalty_repeat", out _)
                ? ReadSingle(root, "penalty_repeat") ?? SamplingPenaltyRepeat
                : ReadSingle(root, "repetition_penalty") ?? SamplingPenaltyRepeat;
            SamplingMirostat = ReadInt32(root, "mirostat") ?? SamplingMirostat;
            SamplingMirostatTau = ReadSingle(root, "mirostat_tau") ?? SamplingMirostatTau;
            SamplingMirostatEta = ReadSingle(root, "mirostat_eta") ?? SamplingMirostatEta;
        }
    }

    /// <summary>Writes the metadata, in the order the inference engine's converter writes it.</summary>
    /// <param name="writer">The file being built.</param>
    internal void WriteTo(GgufWriter writer)
    {
        WriteSamplingTo(writer);
        writer.AddString("general.name", Name);
        writer.AddString("general.author", Author);
        writer.AddString("general.version", Version);
        writer.AddString("general.organization", Organization);
        writer.AddString("general.finetune", Finetune);
        writer.AddString("general.basename", Basename);
        writer.AddString("general.description", Description);
        writer.AddString("general.quantized_by", QuantizedBy);
        writer.AddString("general.size_label", SizeLabel);
        writer.AddString("general.license", License);
        writer.AddString("general.license.name", LicenseName);
        writer.AddString("general.license.link", LicenseLink);
        writer.AddString("general.source.url", SourceUrl);
        writer.AddString("general.source.doi", SourceDoi);
        writer.AddString("general.source.uuid", SourceUuid);
        writer.AddString("general.source.repo_url", SourceRepoUrl);
        if (Tags != null)
        {
            writer.AddArray("general.tags", GgufValueType.String, Tags.ToArray());
        }

        if (Languages != null)
        {
            writer.AddArray("general.languages", GgufValueType.String, Languages.ToArray());
        }
    }

    private void WriteSamplingTo(GgufWriter writer)
    {
        writer.AddString("general.sampling.sequence", SamplingSequence);
        if (SamplingTopK.HasValue)
        {
            writer.AddInt32("general.sampling.top_k", SamplingTopK.Value);
        }

        AddSingle(writer, "general.sampling.top_p", SamplingTopP);
        AddSingle(writer, "general.sampling.min_p", SamplingMinP);
        AddSingle(writer, "general.sampling.xtc_probability", SamplingXtcProbability);
        AddSingle(writer, "general.sampling.xtc_threshold", SamplingXtcThreshold);
        AddSingle(writer, "general.sampling.temp", SamplingTemp);
        if (SamplingPenaltyLastN.HasValue)
        {
            writer.AddInt32("general.sampling.penalty_last_n", SamplingPenaltyLastN.Value);
        }

        AddSingle(writer, "general.sampling.penalty_repeat", SamplingPenaltyRepeat);
        if (SamplingMirostat.HasValue)
        {
            writer.AddInt32("general.sampling.mirostat", SamplingMirostat.Value);
        }

        AddSingle(writer, "general.sampling.mirostat_tau", SamplingMirostatTau);
        AddSingle(writer, "general.sampling.mirostat_eta", SamplingMirostatEta);
    }

    private static void AddSingle(GgufWriter writer, string key, float? value)
    {
        if (value.HasValue)
        {
            writer.AddFloat32(key, value.Value);
        }
    }

    private static int? ReadInt32(JsonElement root, string key)
    {
        return root.TryGetProperty(key, out JsonElement value) && value.ValueKind == JsonValueKind.Number
            && value.TryGetInt32(out int number)
                ? number
                : null;
    }

    private static float? ReadSingle(JsonElement root, string key)
    {
        return root.TryGetProperty(key, out JsonElement value) && value.ValueKind == JsonValueKind.Number
            ? (float)value.GetDouble()
            : null;
    }

    private void ApplyModelCard(ModelCard card)
    {
        UseString(card, "name", value => Name = Name ?? value);
        UseString(card, "author", value => Author = Author ?? value);
        UseString(card, "version", value => Version = Version ?? value);
        UseString(card, "organization", value => Organization = Organization ?? value);
        UseString(card, "description", value => Description = Description ?? value);
        UseString(card, "finetune", value => Finetune = Finetune ?? value);
        UseString(card, "basename", value => Basename = Basename ?? value);
        UseString(card, "size_label", value => SizeLabel = SizeLabel ?? value);
        UseString(card, "url", value => SourceUrl = SourceUrl ?? value);
        UseString(card, "doi", value => SourceDoi = SourceDoi ?? value);
        UseString(card, "uuid", value => SourceUuid = SourceUuid ?? value);
        UseString(card, "repo_url", value => SourceRepoUrl = SourceRepoUrl ?? value);

        UseString(card, "model_name", value => Name = Name ?? value);
        UseString(card, "model_author", value => Author = Author ?? value);
        UseString(card, "model_version", value => Version = Version ?? value);
        UseString(card, "model_organization", value => Organization = Organization ?? value);
        UseString(card, "model_description", value => Description = Description ?? value);
        UseString(card, "model_finetune", value => Finetune = Finetune ?? value);
        UseString(card, "model_basename", value => Basename = Basename ?? value);
        UseString(card, "model_size_label", value => SizeLabel = SizeLabel ?? value);
        UseString(card, "model_url", value => SourceUrl = SourceUrl ?? value);
        UseString(card, "model_doi", value => SourceDoi = SourceDoi ?? value);
        UseString(card, "model_uuid", value => SourceUuid = SourceUuid ?? value);
        UseString(card, "model_repo_url", value => SourceRepoUrl = SourceRepoUrl ?? value);

        UseString(card, "model_creator", value => Author = Author ?? value);
        UseString(card, "model_type", value => Basename = Basename ?? value);

        UseString(card, "license", value => License = License ?? value);
        UseString(card, "license_name", value => LicenseName = LicenseName ?? value);
        UseString(card, "license_link", value => LicenseLink = LicenseLink ?? value);

        Tags = AppendStrings(card, "tags", Tags);
        Tags = AppendStrings(card, "pipeline_tag", Tags);
        Languages = AppendStrings(card, "languages", Languages);
        Languages = AppendStrings(card, "language", Languages);
    }

    private void ApplyNameOrPath(HuggingFaceConfig config, long totalParameters)
    {
        string nameOrPath = config == null ? null : config.GetString("_name_or_path");
        if (nameOrPath == null || CountSlashes(nameOrPath) > 1)
        {
            return;
        }

        ApplyComponents(ModelIdComponents.Parse(nameOrPath, totalParameters));
    }

    private void ApplyModelId(string modelId, long totalParameters)
    {
        ApplyComponents(ModelIdComponents.Parse(modelId, totalParameters));
    }

    private void ApplyComponents(ModelIdComponents components)
    {
        if (components == null)
        {
            return;
        }

        if (Name == null && components.FullName != null)
        {
            Name = ModelIdComponents.IdToTitle(components.FullName);
        }

        if (Organization == null && components.Organization != null)
        {
            Organization = ModelIdComponents.IdToTitle(components.Organization);
        }

        if (Basename == null && components.Basename != null)
        {
            Basename = components.Basename;
        }

        if (Finetune == null && components.Finetune != null)
        {
            Finetune = components.Finetune;
        }

        if (Version == null && components.Version != null)
        {
            Version = components.Version;
        }

        if (SizeLabel == null && components.SizeLabel != null)
        {
            SizeLabel = components.SizeLabel;
        }
    }

    private static void UseString(ModelCard card, string key, Action<string> assign)
    {
        if (card.TryGetString(key, out string value))
        {
            assign(value);
        }
    }

    private static List<string> AppendStrings(ModelCard card, string key, List<string> target)
    {
        if (!card.TryGetStrings(key, out IReadOnlyList<string> values))
        {
            return target;
        }

        List<string> result = target ?? new List<string>();
        for (int i = 0; i < values.Count; i++)
        {
            result.Add(values[i]);
        }

        return result;
    }

    private static int CountSlashes(string value)
    {
        int count = 0;
        foreach (char character in value)
        {
            if (character == '/')
            {
                count++;
            }
        }

        return count;
    }
}
