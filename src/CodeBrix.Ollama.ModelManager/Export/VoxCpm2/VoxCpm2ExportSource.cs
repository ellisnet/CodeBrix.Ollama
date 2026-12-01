namespace CodeBrix.Ollama.ModelManager;

/// <summary>
/// Where an exported VoxCPM2's weights came from, as the source bundle records it: what <c>voxcpm2.json</c> states
/// as its provenance.
/// </summary>
internal sealed class VoxCpm2ExportSource
{
    /// <summary>
    /// Initializes a source record.
    /// </summary>
    /// <param name="model">The source model, spelled as it is stored.</param>
    /// <param name="repository">The repository the source bundle was pulled from, or <see langword="null"/>.</param>
    /// <param name="revision">The commit the source bundle's listing resolved to, or <see langword="null"/>.</param>
    internal VoxCpm2ExportSource(string model, string repository, string revision)
    {
        Model = model;
        Repository = repository;
        Revision = revision;
    }

    /// <summary>The source model, spelled as it is stored.</summary>
    internal string Model { get; }

    /// <summary>The repository the source bundle was pulled from, or <see langword="null"/> for an imported folder.</summary>
    internal string Repository { get; }

    /// <summary>The commit the source bundle's listing resolved to, or <see langword="null"/> when it has none.</summary>
    internal string Revision { get; }
}
