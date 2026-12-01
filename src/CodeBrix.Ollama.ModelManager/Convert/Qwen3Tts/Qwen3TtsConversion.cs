using System;
using System.Collections.Generic;
using System.IO;
using System.Threading;
using System.Threading.Tasks;

namespace CodeBrix.Ollama.ModelManager; //was previously: conversion/qwen3tts.py@b12891, conversion/base.py@b12891;

/// <summary>
/// Turns a Qwen3-TTS checkpoint directory - the publisher's original files - into the two GGUF files the inference
/// engine's Qwen3-TTS support loads: the backbone (<c>qwen3tts</c>) and the multimodal projector (<c>clip</c>,
/// type <c>mmproj</c>) that holds the code predictor, the audio decoder and, for the Base variant, the speaker
/// encoder.
/// </summary>
/// <remarks>
/// <para>
/// It reads <c>config.json</c>, <c>generation_config.json</c>, <c>model.safetensors</c>, the GPT-2 byte-level
/// tokenizer files (<c>vocab.json</c>, <c>merges.txt</c>, <c>tokenizer_config.json</c>), the model card, and the
/// speech tokenizer's <c>speech_tokenizer/config.json</c> and weights. It writes what the engine's own converter
/// writes for the same checkpoint, key by key and tensor by tensor, with one deliberate extension: a checkpoint
/// with no speaker encoder - VoiceDesign, CustomVoice - gets a generation-only projector, which the engine's
/// loader accepts and the engine's converter does not write. See <see cref="Qwen3TtsBackbone"/> and
/// <see cref="Qwen3TtsProjector"/> for the two files.
/// </para>
/// <para>
/// Nothing is held whole that does not have to be: every tensor is read when it is written, the folded token
/// embedding table a block of rows at a time.
/// </para>
/// </remarks>
internal static class Qwen3TtsConversion
{
    /// <summary>The status reported before the projector file is written.</summary>
    internal const string WritingProjectorStatus = "writing projector gguf";

    /// <summary>Converts a Qwen3-TTS checkpoint directory into its two GGUF files.</summary>
    /// <param name="sourceDirectory">The checkpoint directory.</param>
    /// <param name="backboneDestination">The stream the backbone file is written to.</param>
    /// <param name="projectorDestination">The stream the projector file is written to.</param>
    /// <param name="options">The conversion options, or <see langword="null"/> for the defaults.</param>
    /// <param name="progress">Where the statuses go, or <see langword="null"/>.</param>
    /// <param name="cancellationToken">A token that cancels the conversion.</param>
    /// <returns>What was converted and how.</returns>
    /// <exception cref="NotSupportedException">The checkpoint needs something this version does not write.</exception>
    /// <exception cref="CheckpointFormatException">The checkpoint is not the model its files describe.</exception>
    internal static async Task<ConvertResult> ConvertAsync(string sourceDirectory, Stream backboneDestination,
        Stream projectorDestination, ConvertOptions options, IProgress<PullProgress> progress,
        CancellationToken cancellationToken)
    {
        if (sourceDirectory == null)
        {
            throw new ArgumentNullException(nameof(sourceDirectory));
        }

        if (backboneDestination == null)
        {
            throw new ArgumentNullException(nameof(backboneDestination));
        }

        if (projectorDestination == null)
        {
            throw new ArgumentNullException(nameof(projectorDestination));
        }

        ConvertOptions effective = options ?? new ConvertOptions();
        if (!Directory.Exists(sourceDirectory))
        {
            throw new CheckpointFormatException("The folder \"" + sourceDirectory + "\" does not exist.");
        }

        progress?.Report(new PullProgress(GgufConversion.ReadingStatus));
        string configPath = Path.Combine(sourceDirectory, GgufConvert.ConfigFileName);
        Qwen3TtsConfig config = await Qwen3TtsConfig.LoadAsync(sourceDirectory, cancellationToken)
            .ConfigureAwait(false);
        if (!Qwen3TtsTextProjectionFold.IsSupportedActivation(config.HiddenActivation))
        {
            throw new NotSupportedException("The file \"" + configPath + "\" gives the text projection the " +
                "activation \"" + (config.HiddenActivation ?? "(none)") + "\". This version folds a silu or relu " +
                "text projection into the embedding table.");
        }

        HuggingFaceConfig rootConfig = await HuggingFaceConfig.LoadAsync(sourceDirectory, cancellationToken)
            .ConfigureAwait(false);
        string modelId = effective.ModelId ?? Path.GetFileName(
            Path.TrimEndingDirectorySeparator(Path.GetFullPath(sourceDirectory)));
        ModelCard card = await ModelCard.LoadAsync(sourceDirectory, cancellationToken).ConfigureAwait(false);
        TokenizerConfig tokenizerConfig = await TokenizerConfig.LoadAsync(sourceDirectory, cancellationToken)
            .ConfigureAwait(false);

        using (CheckpointWeights weights = await CheckpointWeights.OpenAsync(sourceDirectory, cancellationToken)
                   .ConfigureAwait(false))
        using (CheckpointWeights codec = await CheckpointWeights.OpenAsync(
                   Path.Combine(sourceDirectory, Qwen3TtsConfig.SpeechTokenizerDirectory), cancellationToken)
                   .ConfigureAwait(false))
        {
            // The backbone.
            GgufFileType backboneType = ResolveFileType(effective.OutputType,
                Qwen3TtsBackbone.SelectTensors(weights.Tensors));
            Qwen3TtsTensorPlan backbone = Qwen3TtsBackbone.Plan(config, weights, backboneType);
            TokenizerExport tokenizer = await Gpt2BpeTokenizerExport.LoadAsync(sourceDirectory, rootConfig,
                tokenizerConfig, effective.AddedSpecialTokens, config.TextVocabularySize, cancellationToken)
                .ConfigureAwait(false);
            Qwen3TtsBackbone.ExtendVocabulary(tokenizer, config, tokenizerConfig);

            var backboneWriter = new GgufWriter(Qwen3TtsBackbone.ArchitectureName);
            backboneWriter.AddString("general.type", "model");
            ModelMetadata backboneMetadata = await LoadMetadataAsync(sourceDirectory, card, rootConfig, modelId,
                backbone.ParameterCount, cancellationToken).ConfigureAwait(false);
            backboneMetadata.WriteTo(backboneWriter);
            Qwen3TtsBackbone.WriteParameters(backboneWriter, config, backboneType, configPath);
            backboneWriter.AddUInt32("general.quantization_version", GgufConversion.QuantizationVersion);
            tokenizer.WriteTo(backboneWriter);
            AddTensors(backboneWriter, backbone);

            // The projector, planned before anything is written so that a checkpoint it cannot place is refused
            // before the backbone's gigabytes are.
            GgufFileType projectorType = ResolveFileType(effective.OutputType,
                Qwen3TtsProjector.SelectTensors(weights.Tensors));
            Qwen3TtsTensorPlan projector = Qwen3TtsProjector.Plan(config, weights, codec, projectorType);
            var projectorWriter = new GgufWriter(Qwen3TtsProjector.ArchitectureName);
            projectorWriter.AddString("general.type", "mmproj");
            ModelMetadata projectorMetadata = await LoadMetadataAsync(sourceDirectory, card, rootConfig, modelId,
                projector.ParameterCount, cancellationToken).ConfigureAwait(false);
            projectorMetadata.WriteTo(projectorWriter);
            Qwen3TtsProjector.WriteParameters(projectorWriter, config, projectorType);
            projectorWriter.AddUInt32("general.quantization_version", GgufConversion.QuantizationVersion);
            AddTensors(projectorWriter, projector);

            progress?.Report(new PullProgress(GgufConversion.WritingStatus));
            long backboneBytes = await backboneWriter.WriteAsync(backboneDestination, cancellationToken)
                .ConfigureAwait(false);
            progress?.Report(new PullProgress(WritingProjectorStatus));
            long projectorBytes = await projectorWriter.WriteAsync(projectorDestination, cancellationToken)
                .ConfigureAwait(false);

            return new ConvertResult(modelId, CheckpointArchitecture.Qwen3Tts, backbone.Tensors.Count, backboneBytes,
                weights.TotalBytes + codec.TotalBytes, ToOutputType(backboneType), GgufConversion.ToolName,
                typeof(Qwen3TtsConversion).Assembly.GetName().Version.ToString(), projector.Tensors.Count,
                projectorBytes);
        }
    }

    /// <summary>Converts a checkpoint directory into two GGUF files on disk.</summary>
    /// <param name="sourceDirectory">The checkpoint directory.</param>
    /// <param name="backbonePath">The backbone file to write.</param>
    /// <param name="projectorPath">The projector file to write.</param>
    /// <param name="options">The conversion options, or <see langword="null"/> for the defaults.</param>
    /// <param name="progress">Where the statuses go, or <see langword="null"/>.</param>
    /// <param name="cancellationToken">A token that cancels the conversion.</param>
    /// <returns>What was converted and how.</returns>
    internal static async Task<ConvertResult> ConvertAsync(string sourceDirectory, string backbonePath,
        string projectorPath, ConvertOptions options, IProgress<PullProgress> progress,
        CancellationToken cancellationToken)
    {
        using (var backbone = new FileStream(backbonePath, FileMode.Create, FileAccess.Write, FileShare.None,
                   1 << 16, FileOptions.Asynchronous | FileOptions.SequentialScan))
        using (var projector = new FileStream(projectorPath, FileMode.Create, FileAccess.Write, FileShare.None,
                   1 << 16, FileOptions.Asynchronous | FileOptions.SequentialScan))
        {
            return await ConvertAsync(sourceDirectory, backbone, projector, options, progress, cancellationToken)
                .ConfigureAwait(false);
        }
    }

    /// <summary>
    /// Decides the file type, from what was asked for and what the file's own source tensors are: the first
    /// tensor of two or more dimensions that is bfloat16 or float16 decides, and with none, float16.
    /// </summary>
    /// <param name="requested">The type the caller asked for.</param>
    /// <param name="tensors">The tensors the file is made from, in the order they are read.</param>
    /// <returns>The file type.</returns>
    /// <remarks>
    /// The engine's converter looks PAST a tensor of another type rather than stopping at it, and this does the
    /// same; the two agree on every checkpoint whose first large tensor is a 16-bit one.
    /// </remarks>
    internal static GgufFileType ResolveFileType(GgufOutputType requested, IReadOnlyList<CheckpointTensor> tensors)
    {
        switch (requested)
        {
            case GgufOutputType.F32:
                return GgufFileType.F32;
            case GgufOutputType.F16:
                return GgufFileType.F16;
            case GgufOutputType.BF16:
                return GgufFileType.BF16;
            default:
                break;
        }

        foreach (CheckpointTensor tensor in tensors)
        {
            if (tensor.Shape.Count < 2)
            {
                continue;
            }

            if (tensor.DataType == CheckpointDataType.BF16)
            {
                return GgufFileType.BF16;
            }

            if (tensor.DataType == CheckpointDataType.F16)
            {
                return GgufFileType.F16;
            }
        }

        return GgufFileType.F16;
    }

    private static async Task<ModelMetadata> LoadMetadataAsync(string directory, ModelCard card,
        HuggingFaceConfig config, string modelId, long parameterCount, CancellationToken cancellationToken)
    {
        ModelMetadata metadata = ModelMetadata.Load(card, config, modelId, parameterCount);
        await metadata.ApplyGenerationConfigAsync(directory, cancellationToken).ConfigureAwait(false);
        metadata.Name = metadata.Name ?? modelId;
        if (metadata.SizeLabel == null && parameterCount > 0)
        {
            metadata.SizeLabel = ModelIdComponents.SizeLabelFromParameterCount(parameterCount);
        }

        return metadata;
    }

    private static void AddTensors(GgufWriter writer, Qwen3TtsTensorPlan plan)
    {
        foreach (GgufWriterTensor tensor in plan.Tensors)
        {
            writer.AddTensor(tensor);
        }
    }

    private static GgufOutputType ToOutputType(GgufFileType fileType)
    {
        switch (fileType)
        {
            case GgufFileType.F32:
                return GgufOutputType.F32;
            case GgufFileType.BF16:
                return GgufOutputType.BF16;
            default:
                return GgufOutputType.F16;
        }
    }
}
