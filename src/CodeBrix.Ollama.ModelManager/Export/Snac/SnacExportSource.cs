namespace CodeBrix.Ollama.ModelManager;

/// <summary>
/// Where a SNAC decoder's weights came from, as the source bundle records it: what <c>snac_decoder.json</c>
/// states as the decoder's provenance.
/// </summary>
internal sealed class SnacExportSource
{
    /// <summary>
    /// Initializes a source record.
    /// </summary>
    /// <param name="model">The source model, spelled as it is stored.</param>
    /// <param name="repository">The repository the source bundle was pulled from, or <see langword="null"/>.</param>
    /// <param name="revision">The commit the source bundle's listing resolved to, or <see langword="null"/>.</param>
    /// <param name="checkpointFile">The checkpoint file's path in the source bundle.</param>
    internal SnacExportSource(string model, string repository, string revision, string checkpointFile)
    {
        Model = model;
        Repository = repository;
        Revision = revision;
        CheckpointFile = checkpointFile;
    }

    /// <summary>The source model, spelled as it is stored.</summary>
    internal string Model { get; }

    /// <summary>The repository the source bundle was pulled from, or <see langword="null"/> for an imported folder.</summary>
    internal string Repository { get; }

    /// <summary>The commit the source bundle's listing resolved to, or <see langword="null"/> when it has none.</summary>
    internal string Revision { get; }

    /// <summary>The checkpoint file's path in the source bundle, for example <c>pytorch_model.bin</c>.</summary>
    internal string CheckpointFile { get; }
}
