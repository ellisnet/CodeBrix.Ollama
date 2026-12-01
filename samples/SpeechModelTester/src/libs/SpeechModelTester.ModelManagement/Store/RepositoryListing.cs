using System;

namespace SpeechModelTester.ModelManagement;

/// <summary>
/// What the Hub says a pinned repository holds, asked before anything is downloaded: how many files, how
/// many bytes, and the licence the publisher states.
/// </summary>
public sealed class RepositoryListing
{
    /// <summary>
    /// Records one listing.
    /// </summary>
    /// <param name="repository">The repository that was listed.</param>
    /// <param name="resolvedRevision">The commit the listing is pinned to.</param>
    /// <param name="fileCount">How many files will be pulled.</param>
    /// <param name="totalBytes">The sum of the sizes the Hub states for them.</param>
    /// <param name="licenseId">The licence identifier the publisher states, or <see langword="null"/>.</param>
    /// <param name="licenseSource">Where that statement was read, or <see langword="null"/>.</param>
    /// <exception cref="ArgumentNullException">The repository is <see langword="null"/>.</exception>
    /// <exception cref="ArgumentOutOfRangeException">A count or a size is negative.</exception>
    public RepositoryListing(
        PinnedRepository repository,
        string resolvedRevision,
        int fileCount,
        long totalBytes,
        string licenseId,
        string licenseSource)
    {
        ArgumentNullException.ThrowIfNull(repository);
        ArgumentOutOfRangeException.ThrowIfNegative(fileCount);
        ArgumentOutOfRangeException.ThrowIfNegative(totalBytes);

        Repository = repository;
        ResolvedRevision = resolvedRevision;
        FileCount = fileCount;
        TotalBytes = totalBytes;
        LicenseId = licenseId;
        LicenseSource = licenseSource;
    }

    /// <summary>Gets the repository that was listed.</summary>
    public PinnedRepository Repository { get; }

    /// <summary>Gets the commit the listing is pinned to.</summary>
    public string ResolvedRevision { get; }

    /// <summary>Gets how many files will be pulled.</summary>
    public int FileCount { get; }

    /// <summary>Gets the sum of the sizes the Hub states for them.</summary>
    public long TotalBytes { get; }

    /// <summary>Gets the licence identifier the publisher states, or <see langword="null"/>.</summary>
    public string LicenseId { get; }

    /// <summary>Gets where the licence statement was read, or <see langword="null"/>.</summary>
    public string LicenseSource { get; }
}
