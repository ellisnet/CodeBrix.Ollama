using System;
using System.Collections.Generic;
using System.IO;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using CodeBrix.Ollama.Core;

namespace CodeBrix.Ollama.ModelManager;

/// <summary>
/// The <see cref="ExportRoute.VoxCpm2"/> route: OpenBMB's VoxCPM2 text-to-speech model, as its publisher ships it,
/// turned into the ONNX graphs a managed runner drives - in managed code, with no Python anywhere.
/// </summary>
/// <remarks>
/// <para>
/// THE SOURCE is a bundle holding the publisher's <c>config.json</c>, <c>model.safetensors</c> (bfloat16),
/// <c>audiovae.pth</c> (a PyTorch zip pickle whose state dictionary is under <c>state_dict</c>, read by this
/// library's restricted reader, which imports and runs nothing) and the tokenizer files at its root. Both
/// checkpoints are read straight out of the store's blobs, one tensor at a time.
/// </para>
/// <para>
/// WHAT IS WRITTEN: seven graphs, each with its weights in a side file beside it -
/// <see cref="VoxCpm2GraphNames.TextEmbeddingFile"/>, <see cref="VoxCpm2GraphNames.BaseLmFile"/>,
/// <see cref="VoxCpm2GraphNames.ResidualLmFile"/>, <see cref="VoxCpm2GraphNames.LocalEncoderFile"/>,
/// <see cref="VoxCpm2GraphNames.LocalDitFile"/>, <see cref="VoxCpm2GraphNames.HeadsFile"/> and
/// <see cref="VoxCpm2GraphNames.AudioVaeDecoderFile"/> - and <c>voxcpm2.json</c>, which describes them and the
/// generation loop that drives them, and copies of <c>tokenizer.json</c>, <c>tokenizer_config.json</c> and
/// <c>special_tokens_map.json</c>. The publisher's <c>tokenization_voxcpm2.py</c> is neither copied nor read. The
/// audio VAE's encoder, which only voice cloning uses, is not exported.
/// </para>
/// <para>
/// PRECISION: <c>int8</c> stores the linear layers of the four transformer stacks as 8-bit block-quantized
/// <c>MatMulNBits</c> weights (<see cref="VoxCpm2BlockQuantizer"/>) and every other weight in single precision;
/// <c>fp32</c> keeps every weight in single precision. Anything else is refused before anything is read.
/// </para>
/// </remarks>
internal static class VoxCpm2Export
{
    /// <summary>The configuration file at the bundle root.</summary>
    internal const string ConfigFileName = "config.json";

    /// <summary>The model's checkpoint at the bundle root.</summary>
    internal const string ModelCheckpointFileName = "model.safetensors";

    /// <summary>The audio VAE's checkpoint at the bundle root.</summary>
    internal const string AudioVaeCheckpointFileName = "audiovae.pth";

    /// <summary>The key of <c>audiovae.pth</c>'s top-level dictionary that holds its state dictionary.</summary>
    internal const string AudioVaeStateKey = "state_dict";

    /// <summary>The precision that stores the transformer stacks at eight bits.</summary>
    internal const string Int8Precision = "int8";

    /// <summary>The setting a derived bundle records the source's commit under.</summary>
    internal const string SourceRevisionSetting = "sourceRevision";

    /// <summary>The setting a derived bundle records the linear weight format under.</summary>
    internal const string LinearWeightsSetting = "linearWeights";

    /// <summary>Where the module tree this export reproduces is published.</summary>
    internal const string ReferenceRepository = "https://github.com/OpenBMB/VoxCPM";

    /// <summary>The commit of <see cref="ReferenceRepository"/> the layout and the graphs were checked against.</summary>
    internal const string ReferenceCommit = "300e4260b509066151d623dc9c0aa922cf82232b";

    /// <summary>The tokenizer files the runner reads, copied into the derived bundle unchanged.</summary>
    internal static readonly string[] TokenizerFileNames =
    {
        "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"
    };

    /// <summary>The tool a derived bundle records: this library, which did the work itself.</summary>
    internal static string Tool => OnnxReduce.ManagedTool;

    /// <summary>The tool version a derived bundle records: this library's own assembly version.</summary>
    internal static string ToolVersion => OnnxReduce.ManagedToolVersion;

    /// <summary>
    /// The linear weight format a precision asks for, refusing every precision this route does not write.
    /// </summary>
    /// <param name="options">The caller's options.</param>
    /// <returns>The format.</returns>
    /// <exception cref="ArgumentException">A precision other than <c>int8</c> or <c>fp32</c> was asked for.</exception>
    internal static VoxCpm2LinearFormat RequirePrecision(ExportOptions options)
    {
        string precision = options?.Precision ?? ExportOptions.DefaultPrecision;
        if (string.Equals(precision, Int8Precision, StringComparison.OrdinalIgnoreCase))
        {
            return VoxCpm2LinearFormat.Int8;
        }

        if (string.Equals(precision, ExportOptions.DefaultPrecision, StringComparison.OrdinalIgnoreCase))
        {
            return VoxCpm2LinearFormat.Float32;
        }

        throw new ArgumentException("The VoxCpm2 route exports \"int8\" (8-bit block-quantized transformer " +
            "weights, about 3.3 GB) or \"fp32\" (every weight single precision, about 9.2 GB); precision \"" +
            precision + "\" was asked for.", nameof(options));
    }

    /// <summary>
    /// Reads the source's configuration, refusing a model this route does not export before anything else is done.
    /// </summary>
    /// <param name="configJson">The text of the source's <c>config.json</c>, or <see langword="null"/>.</param>
    /// <param name="sourceName">The source model, for the message.</param>
    /// <returns>The configuration.</returns>
    /// <exception cref="CheckpointFormatException">There is no configuration, or it is not a VoxCPM2 configuration.</exception>
    /// <exception cref="NotSupportedException">The model uses something the exporter does not build.</exception>
    internal static VoxCpm2Config ReadConfig(string configJson, string sourceName)
    {
        if (configJson == null)
        {
            throw new CheckpointFormatException("The model " + sourceName + " holds no " + ConfigFileName +
                " at its root, so it is not a VoxCPM2 checkpoint the VoxCpm2 route can export.");
        }

        return VoxCpm2Config.Parse(configJson, sourceName + "/" + ConfigFileName);
    }

    /// <summary>
    /// Finds a file the route reads at the bundle root.
    /// </summary>
    /// <param name="files">The source bundle's files.</param>
    /// <param name="name">The file's name.</param>
    /// <param name="sourceName">The source model, for the message.</param>
    /// <returns>The file.</returns>
    /// <exception cref="CheckpointFormatException">The bundle does not hold the file at its root.</exception>
    internal static ResolvedFile FindFile(IReadOnlyList<ResolvedFile> files, string name, string sourceName)
    {
        if (files != null)
        {
            foreach (ResolvedFile file in files)
            {
                if (string.Equals(file.Name, name, StringComparison.Ordinal))
                {
                    return file;
                }
            }
        }

        throw new CheckpointFormatException("The model " + sourceName + " holds no " + name + " at its root, which " +
            "the VoxCpm2 route needs: a VoxCPM2 bundle is config.json, model.safetensors, audiovae.pth, " +
            string.Join(", ", TokenizerFileNames) + ".");
    }

    /// <summary>
    /// The settings a derived bundle records: what every export records, the commit of the source and the linear
    /// weight format.
    /// </summary>
    /// <param name="options">The caller's options.</param>
    /// <param name="sourceRevision">The commit the source bundle's listing resolved to, or <see langword="null"/>.</param>
    /// <param name="format">The linear weight format.</param>
    /// <returns>The settings, as strings.</returns>
    internal static IReadOnlyDictionary<string, string> SettingsFor(ExportOptions options, string sourceRevision,
        VoxCpm2LinearFormat format)
    {
        var settings = new Dictionary<string, string>(StringComparer.Ordinal);
        foreach (KeyValuePair<string, string> setting in OnnxExport.SettingsFor(ExportRoute.VoxCpm2, options))
        {
            settings[setting.Key] = setting.Value;
        }

        settings[SourceRevisionSetting] = sourceRevision ?? string.Empty;
        settings[LinearWeightsSetting] = format == VoxCpm2LinearFormat.Int8
            ? "MatMulNBits-8bit-block32-symmetric"
            : "float32";
        return settings;
    }

    /// <summary>
    /// Reads a VoxCPM2 checkpoint and writes every graph, the metadata and the tokenizer files into a folder.
    /// </summary>
    /// <param name="config">The source's configuration.</param>
    /// <param name="modelPath">The <c>model.safetensors</c> file on disk.</param>
    /// <param name="audioVaePath">The <c>audiovae.pth</c> file on disk.</param>
    /// <param name="tokenizerFiles">Each tokenizer file's name and its path on disk.</param>
    /// <param name="outputDirectory">The folder to write into; it is created if it is missing.</param>
    /// <param name="source">Where the weights came from, for the metadata and the messages.</param>
    /// <param name="format">How the transformer stacks' linear layers are stored.</param>
    /// <param name="progress">Called with each file's name as it is started, or <see langword="null"/>.</param>
    /// <param name="cancellationToken">A token that cancels the work.</param>
    /// <returns>What was written.</returns>
    /// <exception cref="CheckpointFormatException">A checkpoint is not the model its configuration describes.</exception>
    /// <exception cref="PickleRefusedException">The audio VAE's pickle asks for something the reader refuses.</exception>
    internal static async Task<OnnxExportRun> RunAsync(VoxCpm2Config config, string modelPath, string audioVaePath,
        IReadOnlyList<KeyValuePair<string, string>> tokenizerFiles, string outputDirectory, VoxCpm2ExportSource source,
        VoxCpm2LinearFormat format, Action<string> progress, CancellationToken cancellationToken)
    {
        if (config == null)
        {
            throw new ArgumentNullException(nameof(config));
        }

        if (source == null)
        {
            throw new ArgumentNullException(nameof(source));
        }

        if (tokenizerFiles == null)
        {
            throw new ArgumentNullException(nameof(tokenizerFiles));
        }

        Directory.CreateDirectory(outputDirectory);
        string modelLabel = source.Model + " (" + ModelCheckpointFileName + ")";
        string vaeLabel = source.Model + " (" + AudioVaeCheckpointFileName + ")";
        var vaeLayout = new VoxCpm2AudioVaeLayout(config.AudioVae);
        var graphs = new List<VoxCpm2WrittenGraph>();
        int bucket;
        VoxCpm2CheckpointPlan modelPlan;
        VoxCpm2CheckpointPlan vaePlan;

        using (SafetensorsReader modelReader = await SafetensorsReader.OpenAsync(modelPath, cancellationToken)
            .ConfigureAwait(false))
        using (PyTorchZipReader vaeReader = await PyTorchZipReader.OpenAsync(audioVaePath, AudioVaeStateKey,
            cancellationToken).ConfigureAwait(false))
        {
            //Both files are accounted for before a single graph is written, so a checkpoint of another model is
            //refused with nothing on disk.
            modelPlan = VoxCpm2CheckpointPlan.CreateModel(modelReader.Tensors, config, modelLabel);
            vaePlan = VoxCpm2CheckpointPlan.CreateAudioVae(vaeReader.Tensors, vaeLayout, vaeLabel);

            var modelWeights = new VoxCpm2CheckpointWeights(modelReader, modelPlan, modelLabel);
            var builder = new VoxCpm2TransformerGraphBuilder(config, modelWeights, format);
            graphs.Add(await WriteGraphAsync(outputDirectory, "text_embedding", VoxCpm2GraphNames.TextEmbeddingFile,
                "VoxCPM2 text embedding (base_lm.embed_tokens): input_ids -> inputs_embeds.",
                builder.BuildTextEmbeddingAsync, progress, cancellationToken).ConfigureAwait(false));
            graphs.Add(await WriteGraphAsync(outputDirectory, "base_lm", VoxCpm2GraphNames.BaseLmFile,
                "VoxCPM2 text-semantic LM (MiniCPM-4) with the scalar quantizer: inputs_embeds and the key-value " +
                "cache -> hidden_states, fsq_hidden_states and the new cache. See voxcpm2.json.",
                builder.BuildBaseLmAsync, progress, cancellationToken).ConfigureAwait(false));
            graphs.Add(await WriteGraphAsync(outputDirectory, "residual_lm", VoxCpm2GraphNames.ResidualLmFile,
                "VoxCPM2 residual acoustic LM (MiniCPM-4, no rotary embedding) with fusion_concat_proj: " +
                "lm_hidden_states, audio_embeds and the key-value cache -> hidden_states and the new cache.",
                builder.BuildResidualLmAsync, progress, cancellationToken).ConfigureAwait(false));
            graphs.Add(await WriteGraphAsync(outputDirectory, "local_encoder", VoxCpm2GraphNames.LocalEncoderFile,
                "VoxCPM2 local encoder with enc_to_lm_proj: audio_features [N, patch, feat] -> audio_embeds [N, hidden].",
                builder.BuildLocalEncoderAsync, progress, cancellationToken).ConfigureAwait(false));
            graphs.Add(await WriteGraphAsync(outputDirectory, "local_dit", VoxCpm2GraphNames.LocalDitFile,
                "VoxCPM2 local diffusion transformer (velocity estimator): x, mu, t, cond -> velocity.",
                builder.BuildLocalDitAsync, progress, cancellationToken).ConfigureAwait(false));
            graphs.Add(await WriteGraphAsync(outputDirectory, "heads", VoxCpm2GraphNames.HeadsFile,
                "VoxCPM2 step heads: lm_hidden, residual_hidden -> dit_mu (lm_to_dit_proj ++ res_to_dit_proj) and " +
                "stop_logits (stop_head(silu(stop_proj))).",
                builder.BuildHeadsAsync, progress, cancellationToken).ConfigureAwait(false));
            modelWeights.RequireEveryTensorRead();

            var vaeWeights = new VoxCpm2CheckpointWeights(vaeReader, vaePlan, vaeLabel);
            var vaeBuilder = new VoxCpm2AudioVaeGraphBuilder(vaeLayout, vaeWeights);
            graphs.Add(await WriteGraphAsync(outputDirectory, "audio_vae_decoder",
                VoxCpm2GraphNames.AudioVaeDecoderFile,
                "VoxCPM2 audio VAE decoder (causal, sample-rate conditioned): latents [B, feat, T] -> audio " +
                "[B, 1, samples_per_latent_frame * T] at the output sample rate.",
                vaeBuilder.BuildAsync, progress, cancellationToken).ConfigureAwait(false));
            vaeWeights.RequireEveryTensorRead();
            bucket = vaeBuilder.Bucket;
        }

        var written = new List<string>();
        long total = 0;
        foreach (VoxCpm2WrittenGraph graph in graphs)
        {
            written.Add(graph.File);
            total += graph.FileBytes;
            if (graph.DataFile != null)
            {
                written.Add(graph.DataFile);
                total += graph.DataBytes;
            }
        }

        var tokenizerNames = new List<string>();
        foreach (KeyValuePair<string, string> file in tokenizerFiles)
        {
            progress?.Invoke(file.Key);
            string target = Path.Combine(outputDirectory, file.Key);
            File.Copy(file.Value, target, true);
            tokenizerNames.Add(file.Key);
            written.Add(file.Key);
            total += new FileInfo(target).Length;
        }

        string metadataPath = Path.Combine(outputDirectory, VoxCpm2Metadata.FileName);
        await File.WriteAllTextAsync(metadataPath,
            VoxCpm2Metadata.Write(config, vaeLayout, format, graphs, tokenizerNames, source, modelPlan, vaePlan,
                bucket),
            new UTF8Encoding(false), cancellationToken).ConfigureAwait(false);
        written.Add(VoxCpm2Metadata.FileName);
        total += new FileInfo(metadataPath).Length;
        return new OnnxExportRun(Tool, ToolVersion, written, total);
    }

    private static async Task<VoxCpm2WrittenGraph> WriteGraphAsync(string directory, string role, string fileName,
        string docString, Func<VoxCpm2GraphWriter, CancellationToken, Task> build, Action<string> progress,
        CancellationToken cancellationToken)
    {
        progress?.Invoke(fileName);
        string path = Path.Combine(directory, fileName);
        OnnxModelProto model;
        string dataFile;
        long dataBytes;
        await using (VoxCpm2GraphWriter writer = VoxCpm2GraphWriter.Create(
            Path.GetFileNameWithoutExtension(fileName), docString, directory, fileName))
        {
            await build(writer, cancellationToken).ConfigureAwait(false);
            model = await writer.SaveAsync(path, ToolVersion, cancellationToken).ConfigureAwait(false);
            dataFile = writer.DataFileName;
            dataBytes = writer.DataBytes;
        }

        if (dataBytes == 0 && dataFile != null)
        {
            File.Delete(Path.Combine(directory, dataFile));
            dataFile = null;
        }

        return new VoxCpm2WrittenGraph(role, fileName, dataFile, new FileInfo(path).Length, dataBytes, model);
    }
}
