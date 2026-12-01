using System;
using System.Collections.Generic;

namespace SpeechModelTester.ModelManagement;

/// <summary>
/// One repository of a model, in the store at its pinned commit: where its files are, and whether this
/// run had to download it.
/// </summary>
public sealed class AcquiredRepository
{
    /// <summary>
    /// Records one repository that is in the store.
    /// </summary>
    /// <param name="repository">The pinned repository.</param>
    /// <param name="inspection">What the store holds for it, which must be present.</param>
    /// <param name="wasDownloaded">Whether this run downloaded it.</param>
    /// <exception cref="ArgumentNullException">An argument is <see langword="null"/>.</exception>
    /// <exception cref="ArgumentException">The inspection does not say the repository is present.</exception>
    public AcquiredRepository(PinnedRepository repository, StoredModelInspection inspection, bool wasDownloaded)
    {
        ArgumentNullException.ThrowIfNull(repository);
        ArgumentNullException.ThrowIfNull(inspection);
        if (!inspection.IsPresent)
        {
            throw new ArgumentException(
                repository.StoreName + " " + inspection.Detail + ", so it has not been acquired.",
                nameof(inspection));
        }

        Repository = repository;
        Inspection = inspection;
        WasDownloaded = wasDownloaded;
    }

    /// <summary>Gets the pinned repository.</summary>
    public PinnedRepository Repository { get; }

    /// <summary>Gets what the store holds for it.</summary>
    public StoredModelInspection Inspection { get; }

    /// <summary>Gets whether this run downloaded it, as opposed to finding it already there.</summary>
    public bool WasDownloaded { get; }

    /// <summary>Gets the files, in the order the store lists them.</summary>
    public IReadOnlyList<StoredFile> Files
    {
        get { return Inspection.Files; }
    }

    /// <summary>Gets the licence identifier the store recorded, or <see langword="null"/>.</summary>
    public string LicenseId
    {
        get { return Inspection.LicenseId; }
    }

    /// <summary>
    /// Finds a file by the publisher's relative path, exactly as it is spelled.
    /// </summary>
    /// <param name="name">The publisher's relative path, with forward slashes.</param>
    /// <returns>The file, or <see langword="null"/> when there is none by that name.</returns>
    public StoredFile FindFile(string name)
    {
        foreach (StoredFile file in Inspection.Files)
        {
            if (string.Equals(file.Name, name, StringComparison.Ordinal))
            {
                return file;
            }
        }

        return null;
    }
}
