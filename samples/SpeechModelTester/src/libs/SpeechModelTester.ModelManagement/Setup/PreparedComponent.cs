using System;
using System.Collections.Generic;

namespace SpeechModelTester.ModelManagement;

/// <summary>
/// One part of a prepared model, ready for the runner: what it is, what the store calls it, and the files
/// on disk.
/// </summary>
public sealed class PreparedComponent
{
    private static readonly IReadOnlyList<StoredFile> NoFiles = Array.Empty<StoredFile>();
    private static readonly IReadOnlyList<string> NoPaths = Array.Empty<string>();

    /// <summary>
    /// Records one part.
    /// </summary>
    /// <param name="role">What it is; one of the <see cref="ComponentRoles"/> values.</param>
    /// <param name="storeName">What the store calls it.</param>
    /// <param name="format">The store's model format, for example "pytorch" or "gguf", or <see langword="null"/>.</param>
    /// <param name="modelPath">The GGUF weights file of a GGUF model, or <see langword="null"/> for a bundle.</param>
    /// <param name="files">The files of a bundle, or <see langword="null"/> for none.</param>
    /// <param name="isDerived">Whether the one-time setup made it, as opposed to a publisher.</param>
    /// <param name="projectorPaths">
    /// The projector files of a GGUF model, in manifest order, or <see langword="null"/> for none.
    /// </param>
    /// <exception cref="ArgumentException">The role or the store name is blank.</exception>
    public PreparedComponent(
        string role,
        string storeName,
        string format,
        string modelPath,
        IReadOnlyList<StoredFile> files,
        bool isDerived,
        IReadOnlyList<string> projectorPaths = null)
    {
        if (string.IsNullOrWhiteSpace(role))
        {
            throw new ArgumentException("A role is required.", nameof(role));
        }
        if (string.IsNullOrWhiteSpace(storeName))
        {
            throw new ArgumentException("A store name is required.", nameof(storeName));
        }

        Role = role;
        StoreName = storeName;
        Format = format;
        ModelPath = modelPath;
        Files = files ?? NoFiles;
        IsDerived = isDerived;
        ProjectorPaths = projectorPaths == null || projectorPaths.Count == 0
            ? NoPaths
            : new List<string>(projectorPaths).AsReadOnly();
    }

    /// <summary>Gets what the part is; one of the <see cref="ComponentRoles"/> values.</summary>
    public string Role { get; }

    /// <summary>Gets what the store calls it.</summary>
    public string StoreName { get; }

    /// <summary>Gets the store's model format, or <see langword="null"/>.</summary>
    public string Format { get; }

    /// <summary>Gets the GGUF weights file of a GGUF model, or <see langword="null"/> for a bundle.</summary>
    public string ModelPath { get; }

    /// <summary>Gets the files of a bundle. Empty, never <see langword="null"/>, for a GGUF model.</summary>
    public IReadOnlyList<StoredFile> Files { get; }

    /// <summary>Gets whether the one-time setup made it, as opposed to a publisher.</summary>
    public bool IsDerived { get; }

    /// <summary>
    /// Gets the projector files of a GGUF model, in manifest order - for Qwen3-TTS, the one file that holds
    /// its code predictor and code2wav decoder. Empty, never <see langword="null"/>, when there are none.
    /// </summary>
    public IReadOnlyList<string> ProjectorPaths { get; }

    /// <summary>
    /// Describes an original repository as a part of the model.
    /// </summary>
    /// <param name="repository">The repository, in the store.</param>
    /// <returns>The part.</returns>
    public static PreparedComponent FromRepository(AcquiredRepository repository)
    {
        ArgumentNullException.ThrowIfNull(repository);
        return new PreparedComponent(
            repository.Repository.Role,
            repository.Repository.StoreName,
            repository.Inspection.Format,
            repository.Inspection.ModelPath,
            repository.Inspection.Files,
            false,
            repository.Inspection.ProjectorPaths);
    }

    /// <summary>
    /// Describes a derived model as a part of the model.
    /// </summary>
    /// <param name="output">The derived model.</param>
    /// <param name="inspection">What the store holds for it, which must be present.</param>
    /// <returns>The part.</returns>
    /// <exception cref="ArgumentException">The inspection does not say the derived model is present.</exception>
    public static PreparedComponent FromDerived(DerivedModel output, StoredModelInspection inspection)
    {
        ArgumentNullException.ThrowIfNull(output);
        ArgumentNullException.ThrowIfNull(inspection);
        if (!inspection.IsPresent)
        {
            throw new ArgumentException(output.StoreName + " " + inspection.Detail + ".", nameof(inspection));
        }

        return new PreparedComponent(
            output.Role,
            output.StoreName,
            inspection.Format,
            inspection.ModelPath,
            inspection.Files,
            true,
            inspection.ProjectorPaths);
    }

    /// <summary>The role and the store name, for a log line or a test failure.</summary>
    /// <returns>A one-line description.</returns>
    public override string ToString()
    {
        return Role + ": " + StoreName;
    }
}
