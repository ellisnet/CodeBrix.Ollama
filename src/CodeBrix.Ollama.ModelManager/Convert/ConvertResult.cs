using System;

namespace CodeBrix.Ollama.ModelManager;

/// <summary>
/// What a conversion produced: the name it was stored under, how it was read, how much it read and wrote, and
/// which tool recorded itself as having done it.
/// </summary>
public sealed class ConvertResult
{
    internal ConvertResult(string name, CheckpointArchitecture architecture, int tensorCount, long outputBytes,
        long sourceBytes, GgufOutputType typeWritten, string tool, string toolVersion)
        : this(name, architecture, tensorCount, outputBytes, sourceBytes, typeWritten, tool, toolVersion, 0, 0)
    {
    }

    internal ConvertResult(string name, CheckpointArchitecture architecture, int tensorCount, long outputBytes,
        long sourceBytes, GgufOutputType typeWritten, string tool, string toolVersion, int projectorTensorCount,
        long projectorBytes)
    {
        Name = name;
        Architecture = architecture;
        TensorCount = tensorCount;
        OutputBytes = outputBytes;
        SourceBytes = sourceBytes;
        TypeWritten = typeWritten;
        Tool = tool;
        ToolVersion = toolVersion;
        ProjectorTensorCount = projectorTensorCount;
        ProjectorBytes = projectorBytes;
    }

    /// <summary>The name the converted model was stored under.</summary>
    public string Name { get; }

    /// <summary>The architecture the checkpoint was read as.</summary>
    public CheckpointArchitecture Architecture { get; }

    /// <summary>
    /// How many tensors the GGUF file carries - for a model written as a backbone and a projector, the backbone.
    /// </summary>
    public int TensorCount { get; }

    /// <summary>The size of the GGUF file in bytes - for a model written as two files, the backbone's.</summary>
    public long OutputBytes { get; }

    /// <summary>
    /// The size of the checkpoint the conversion read, in bytes: every weights file it opened, the speech
    /// tokenizer's included.
    /// </summary>
    public long SourceBytes { get; }

    /// <summary>
    /// How many tensors the projector file carries, or 0 when the conversion wrote no projector. A Qwen3-TTS
    /// checkpoint is written as two files, the backbone and a projector, stored as one model whose
    /// <see cref="ResolvedModel.ProjectorPaths"/> holds the projector.
    /// </summary>
    public int ProjectorTensorCount { get; }

    /// <summary>The size of the projector file in bytes, or 0 when the conversion wrote no projector.</summary>
    public long ProjectorBytes { get; }

    /// <summary>The numeric type the weights were written as; never <see cref="GgufOutputType.Auto"/>.</summary>
    public GgufOutputType TypeWritten { get; }

    /// <summary>The name of the tool that did the conversion.</summary>
    public string Tool { get; }

    /// <summary>The version of the tool that did the conversion.</summary>
    public string ToolVersion { get; }
}
