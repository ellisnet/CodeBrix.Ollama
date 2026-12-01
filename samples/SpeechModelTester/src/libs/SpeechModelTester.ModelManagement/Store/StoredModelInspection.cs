using System;
using System.Collections.Generic;

namespace SpeechModelTester.ModelManagement;

/// <summary>
/// What one look at the store found for one model name: whether it is there, at which revision, under
/// which licence, and the files a runner would open.
/// </summary>
public sealed class StoredModelInspection
{
    private static readonly IReadOnlyList<StoredFile> NoFiles = Array.Empty<StoredFile>();
    private static readonly IReadOnlyList<string> NoPaths = Array.Empty<string>();

    /// <summary>
    /// Records one look at the store.
    /// </summary>
    /// <param name="storeName">The name that was looked up.</param>
    /// <param name="state">What was found.</param>
    /// <param name="detail">
    /// A phrase that says what was found, fit to follow the name in a sentence, for example
    /// "is not in the store".
    /// </param>
    /// <param name="recordedRevision">
    /// The commit the store's record names, or <see langword="null"/> when it names none or nothing was
    /// found.
    /// </param>
    /// <param name="licenseId">The licence identifier the record states, or <see langword="null"/>.</param>
    /// <param name="licenseSource">Where that licence was read, or <see langword="null"/>.</param>
    /// <param name="format">The store's model format, for example "pytorch" or "gguf", or <see langword="null"/>.</param>
    /// <param name="modelPath">
    /// The GGUF weights file of a GGUF model, or <see langword="null"/> for a bundle of files.
    /// </param>
    /// <param name="files">The files of a bundle, in manifest order, or <see langword="null"/> for none.</param>
    /// <param name="totalBytes">Every byte the manifest names.</param>
    /// <param name="projectorPaths">
    /// The projector files of a GGUF model, in manifest order - Qwen3-TTS's code predictor and decoder - or
    /// <see langword="null"/> for none.
    /// </param>
    /// <exception cref="ArgumentException">The name or the detail is blank.</exception>
    public StoredModelInspection(
        string storeName,
        StoredModelState state,
        string detail,
        string recordedRevision,
        string licenseId,
        string licenseSource,
        string format,
        string modelPath,
        IReadOnlyList<StoredFile> files,
        long totalBytes,
        IReadOnlyList<string> projectorPaths = null)
    {
        if (string.IsNullOrWhiteSpace(storeName))
        {
            throw new ArgumentException("A store name is required.", nameof(storeName));
        }
        if (string.IsNullOrWhiteSpace(detail))
        {
            throw new ArgumentException("A detail is required.", nameof(detail));
        }

        StoreName = storeName;
        State = state;
        Detail = detail;
        RecordedRevision = recordedRevision;
        LicenseId = licenseId;
        LicenseSource = licenseSource;
        Format = format;
        ModelPath = modelPath;
        Files = files ?? NoFiles;
        TotalBytes = totalBytes;
        ProjectorPaths = projectorPaths == null || projectorPaths.Count == 0
            ? NoPaths
            : new List<string>(projectorPaths).AsReadOnly();
    }

    /// <summary>Gets the name that was looked up.</summary>
    public string StoreName { get; }

    /// <summary>Gets what was found.</summary>
    public StoredModelState State { get; }

    /// <summary>Gets whether the model is there, complete, and at the expected revision.</summary>
    public bool IsPresent
    {
        get { return State == StoredModelState.Present; }
    }

    /// <summary>Gets a phrase that says what was found, fit to follow the name in a sentence.</summary>
    public string Detail { get; }

    /// <summary>Gets the commit the store's record names, or <see langword="null"/>.</summary>
    public string RecordedRevision { get; }

    /// <summary>Gets the licence identifier the store's record states, or <see langword="null"/>.</summary>
    public string LicenseId { get; }

    /// <summary>Gets where the licence was read, or <see langword="null"/>.</summary>
    public string LicenseSource { get; }

    /// <summary>Gets the store's model format, or <see langword="null"/>.</summary>
    public string Format { get; }

    /// <summary>Gets the GGUF weights file of a GGUF model, or <see langword="null"/> for a bundle.</summary>
    public string ModelPath { get; }

    /// <summary>Gets the files of a bundle, in manifest order. Empty, never <see langword="null"/>, for a GGUF model.</summary>
    public IReadOnlyList<StoredFile> Files { get; }

    /// <summary>Gets every byte the manifest names, or zero when nothing was found.</summary>
    public long TotalBytes { get; }

    /// <summary>
    /// Gets the projector files of a GGUF model, in manifest order (the store's
    /// <c>ResolvedModel.ProjectorPaths</c>). Empty, never <see langword="null"/>, when there are none.
    /// </summary>
    public IReadOnlyList<string> ProjectorPaths { get; }

    /// <summary>
    /// Records that the store holds nothing under a name.
    /// </summary>
    /// <param name="storeName">The name that was looked up.</param>
    /// <param name="detail">Why, as a phrase that follows the name; "is not in the store" when omitted.</param>
    /// <returns>The inspection.</returns>
    public static StoredModelInspection Missing(string storeName, string detail = null)
    {
        return new StoredModelInspection(
            storeName,
            StoredModelState.Missing,
            string.IsNullOrWhiteSpace(detail) ? "is not in the store" : detail,
            null,
            null,
            null,
            null,
            null,
            null,
            0L);
    }

    /// <summary>The name and what was found, for a log line or a test failure.</summary>
    /// <returns>The name followed by the detail.</returns>
    public override string ToString()
    {
        return StoreName + " " + Detail;
    }
}
