using System;
using System.Collections.Generic;
using System.IO;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using CodeBrix.Ollama.Core;

namespace CodeBrix.Ollama.ModelManager;

/// <summary>
/// The <see cref="ExportRoute.SnacDecoder"/> route: a SNAC checkpoint, as its publisher ships it, turned into the
/// ONNX graph of its decoder and the <c>snac_decoder.json</c> that describes it - in managed code, with no Python
/// anywhere.
/// </summary>
/// <remarks>
/// <para>
/// THE SOURCE is a bundle holding the publisher's <c>config.json</c> and one checkpoint at its root -
/// <c>pytorch_model.bin</c>, the zip pickle the publisher ships, read by this library's restricted reader that
/// imports and runs nothing, or a <c>model.safetensors</c> of the same tensors. The checkpoint is read straight
/// out of the store's blob: nothing is laid out first.
/// </para>
/// <para>
/// WHAT IS WRITTEN is the decoder alone, codes to waveform, at single precision: the graph
/// <see cref="SnacDecoderGraphBuilder"/> describes, with every weight inside the one <c>.onnx</c> file, and the
/// metadata <see cref="SnacDecoderMetadata"/> describes. The encoder, which turns audio into codes, is not
/// exported - a text-to-speech model writes codes and needs only to hear them.
/// </para>
/// </remarks>
internal static class SnacDecoderExport
{
    /// <summary>The graph's file name in the derived bundle.</summary>
    internal const string GraphFileName = "snac_decoder.onnx";

    /// <summary>The metadata's file name in the derived bundle.</summary>
    internal const string MetadataFileName = "snac_decoder.json";

    /// <summary>The configuration file a SNAC checkpoint carries at its root.</summary>
    internal const string ConfigFileName = "config.json";

    /// <summary>The setting a derived bundle records the source's commit under.</summary>
    internal const string SourceRevisionSetting = "sourceRevision";

    /// <summary>Where the module tree this export reproduces is published.</summary>
    internal const string ReferenceRepository = "https://github.com/hubertsiuzdak/snac";

    /// <summary>The commit of <see cref="ReferenceRepository"/> the layout and the graph were checked against.</summary>
    internal const string ReferenceCommit = "8f79a718f1ad71f94f79999f0071348227aff22e";

    /// <summary>The checkpoint files the route reads, in the order it looks for them at the bundle root.</summary>
    internal static readonly string[] CheckpointFileNames = { "model.safetensors", "pytorch_model.bin" };

    /// <summary>The tool a derived bundle records: this library, which did the work itself.</summary>
    internal static string Tool => OnnxReduce.ManagedTool;

    /// <summary>The tool version a derived bundle records: this library's own assembly version.</summary>
    internal static string ToolVersion => OnnxReduce.ManagedToolVersion;

    /// <summary>
    /// Refuses every precision but single precision, which is the only one this route writes.
    /// </summary>
    /// <param name="options">The caller's options.</param>
    /// <exception cref="ArgumentException">A precision other than <c>fp32</c> was asked for.</exception>
    internal static void RequirePrecision(ExportOptions options)
    {
        if (options != null && !string.Equals(options.Precision, ExportOptions.DefaultPrecision,
                StringComparison.OrdinalIgnoreCase))
        {
            throw new ArgumentException("The SnacDecoder route exports FP32 only; precision \"" + options.Precision +
                "\" was asked for. Leave ExportOptions.Precision at fp32.", nameof(options));
        }
    }

    /// <summary>
    /// Reads the source's configuration, refusing a model this route does not export before anything else is
    /// done.
    /// </summary>
    /// <param name="configJson">The text of the source's <c>config.json</c>, or <see langword="null"/>.</param>
    /// <param name="sourceName">The source model, for the message.</param>
    /// <returns>The configuration.</returns>
    /// <exception cref="CheckpointFormatException">There is no configuration, or it is not a SNAC configuration.</exception>
    /// <exception cref="NotSupportedException">The model has a decoder layer this route does not build.</exception>
    internal static SnacDecoderConfig ReadConfig(string configJson, string sourceName)
    {
        if (configJson == null)
        {
            throw new CheckpointFormatException("The model " + sourceName + " holds no " + ConfigFileName +
                " at its root, so it is not a SNAC checkpoint the SnacDecoder route can export.");
        }

        return SnacDecoderConfig.Parse(configJson, sourceName + "/" + ConfigFileName);
    }

    /// <summary>
    /// Finds the checkpoint the route reads: the first of <see cref="CheckpointFileNames"/> at the bundle root.
    /// </summary>
    /// <param name="files">The source bundle's files.</param>
    /// <param name="sourceName">The source model, for the message.</param>
    /// <returns>The checkpoint file.</returns>
    /// <exception cref="CheckpointFormatException">The bundle holds neither file at its root.</exception>
    internal static ResolvedFile FindCheckpoint(IReadOnlyList<ResolvedFile> files, string sourceName)
    {
        foreach (string candidate in CheckpointFileNames)
        {
            if (files == null)
            {
                break;
            }

            foreach (ResolvedFile file in files)
            {
                if (string.Equals(file.Name, candidate, StringComparison.Ordinal))
                {
                    return file;
                }
            }
        }

        throw new CheckpointFormatException("The model " + sourceName + " holds neither " +
            string.Join(" nor ", CheckpointFileNames) + " at its root, so there are no SNAC weights to export.");
    }

    /// <summary>
    /// The settings a derived bundle records: what every export records, and the commit of the source.
    /// </summary>
    /// <param name="options">The caller's options.</param>
    /// <param name="sourceRevision">The commit the source bundle's listing resolved to, or <see langword="null"/>.</param>
    /// <returns>The settings, as strings.</returns>
    internal static IReadOnlyDictionary<string, string> SettingsFor(ExportOptions options, string sourceRevision)
    {
        var settings = new Dictionary<string, string>(StringComparer.Ordinal);
        foreach (KeyValuePair<string, string> setting in OnnxExport.SettingsFor(ExportRoute.SnacDecoder, options))
        {
            settings[setting.Key] = setting.Value;
        }

        settings[SourceRevisionSetting] = sourceRevision ?? string.Empty;
        return settings;
    }

    /// <summary>
    /// Reads a SNAC checkpoint and writes the decoder graph and its metadata into a folder.
    /// </summary>
    /// <param name="config">The source's configuration.</param>
    /// <param name="checkpointPath">The checkpoint file on disk: a PyTorch zip pickle, or a safetensors file
    /// when its name ends in <c>.safetensors</c>.</param>
    /// <param name="outputDirectory">The folder to write into; it is created if it is missing.</param>
    /// <param name="source">Where the weights came from, for the metadata and the messages.</param>
    /// <param name="cancellationToken">A token that cancels the work.</param>
    /// <returns>What was written, as relative paths in the folder.</returns>
    /// <exception cref="CheckpointFormatException">The checkpoint is not the model its configuration describes.</exception>
    /// <exception cref="PickleRefusedException">The checkpoint's pickle asks for something the reader refuses.</exception>
    internal static async Task<OnnxExportRun> RunAsync(SnacDecoderConfig config, string checkpointPath,
        string outputDirectory, SnacExportSource source, CancellationToken cancellationToken)
    {
        if (config == null)
        {
            throw new ArgumentNullException(nameof(config));
        }

        if (string.IsNullOrWhiteSpace(checkpointPath))
        {
            throw new ArgumentException("A checkpoint path is required.", nameof(checkpointPath));
        }

        if (source == null)
        {
            throw new ArgumentNullException(nameof(source));
        }

        var layout = new SnacDecoderLayout(config);
        string label = source.Model + " (" + (source.CheckpointFile ?? Path.GetFileName(checkpointPath)) + ")";
        bool safetensors = (source.CheckpointFile ?? checkpointPath)
            .EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase);

        SnacCheckpointPlan plan;
        IReadOnlyDictionary<string, SnacTensor> state;
        using (ICheckpointReader reader = safetensors
            ? await SafetensorsReader.OpenAsync(checkpointPath, cancellationToken).ConfigureAwait(false)
            : await PyTorchZipReader.OpenAsync(checkpointPath, cancellationToken).ConfigureAwait(false))
        {
            plan = SnacCheckpointPlan.Create(reader.Tensors, layout, label);
            state = await SnacDecoderStateReader.ReadAsync(reader, plan, label, cancellationToken)
                .ConfigureAwait(false);
        }

        OnnxModelProto model = SnacDecoderGraphBuilder.Build(layout, state, ToolVersion);
        Directory.CreateDirectory(outputDirectory);
        string graphPath = Path.Combine(outputDirectory, GraphFileName);
        await OnnxModel.FromProto(model, outputDirectory).WriteAsync(graphPath, null, cancellationToken)
            .ConfigureAwait(false);

        string metadataPath = Path.Combine(outputDirectory, MetadataFileName);
        await File.WriteAllTextAsync(metadataPath, SnacDecoderMetadata.Write(layout, plan, GraphFileName, source),
            new UTF8Encoding(false), cancellationToken).ConfigureAwait(false);

        long total = new FileInfo(graphPath).Length + new FileInfo(metadataPath).Length;
        return new OnnxExportRun(Tool, ToolVersion, new[] { GraphFileName, MetadataFileName }, total);
    }
}
