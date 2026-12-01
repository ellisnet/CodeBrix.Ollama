using System;

namespace SpeechModelTester.ModelManagement;

/// <summary>
/// One report from obtaining a model: which repository, which file, how far, and the licence the publisher
/// states. Which members carry something depends on <see cref="Kind"/>; the others are zero or
/// <see langword="null"/>.
/// </summary>
public sealed class AcquireProgress
{
    /// <summary>
    /// Records one report. The factory methods are the ordinary way to make one.
    /// </summary>
    /// <param name="kind">What the report is about.</param>
    /// <param name="repository">The repository it concerns.</param>
    /// <param name="filePath">The publisher's path of the file it concerns, or <see langword="null"/>.</param>
    /// <param name="fileCompletedBytes">How much of that file has arrived.</param>
    /// <param name="fileTotalBytes">How large that file is.</param>
    /// <param name="completedBytes">How much of the whole repository has arrived.</param>
    /// <param name="totalBytes">How large the whole repository is.</param>
    /// <param name="fileCount">How many files the repository holds, or zero when not known.</param>
    /// <param name="licenseId">The licence identifier the publisher states, or <see langword="null"/>.</param>
    /// <param name="licenseSource">Where that statement was read, or <see langword="null"/>.</param>
    /// <param name="message">Words for a person, or <see langword="null"/>.</param>
    /// <exception cref="ArgumentNullException">The repository is <see langword="null"/>.</exception>
    public AcquireProgress(
        AcquireProgressKind kind,
        PinnedRepository repository,
        string filePath,
        long fileCompletedBytes,
        long fileTotalBytes,
        long completedBytes,
        long totalBytes,
        int fileCount,
        string licenseId,
        string licenseSource,
        string message)
    {
        ArgumentNullException.ThrowIfNull(repository);

        Kind = kind;
        Repository = repository;
        FilePath = filePath;
        FileCompletedBytes = fileCompletedBytes;
        FileTotalBytes = fileTotalBytes;
        CompletedBytes = completedBytes;
        TotalBytes = totalBytes;
        FileCount = fileCount;
        LicenseId = licenseId;
        LicenseSource = licenseSource;
        Message = message;
    }

    /// <summary>Gets what the report is about.</summary>
    public AcquireProgressKind Kind { get; }

    /// <summary>Gets the repository the report concerns.</summary>
    public PinnedRepository Repository { get; }

    /// <summary>Gets the publisher's path of the file the report concerns, or <see langword="null"/>.</summary>
    public string FilePath { get; }

    /// <summary>Gets how much of the file has arrived.</summary>
    public long FileCompletedBytes { get; }

    /// <summary>Gets how large the file is, or zero when not known.</summary>
    public long FileTotalBytes { get; }

    /// <summary>Gets how much of the whole repository has arrived.</summary>
    public long CompletedBytes { get; }

    /// <summary>Gets how large the whole repository is, or zero when not known.</summary>
    public long TotalBytes { get; }

    /// <summary>Gets how many files the repository holds, or zero when not known.</summary>
    public int FileCount { get; }

    /// <summary>Gets the licence identifier the publisher states, or <see langword="null"/>.</summary>
    public string LicenseId { get; }

    /// <summary>Gets where the licence statement was read, or <see langword="null"/>.</summary>
    public string LicenseSource { get; }

    /// <summary>Gets words for a person, or <see langword="null"/>.</summary>
    public string Message { get; }

    /// <summary>
    /// Gets the completed fraction of the file in the range 0 to 100, or 0 when its size is not known.
    /// </summary>
    public double FilePercent
    {
        get { return FileTotalBytes > 0L ? 100d * FileCompletedBytes / FileTotalBytes : 0d; }
    }

    /// <summary>
    /// Gets the completed fraction of the repository in the range 0 to 100, or 0 when its size is not
    /// known.
    /// </summary>
    public double Percent
    {
        get { return TotalBytes > 0L ? Math.Min(100d, 100d * CompletedBytes / TotalBytes) : 0d; }
    }

    /// <summary>
    /// A report that the repository is already in the store.
    /// </summary>
    /// <param name="repository">The repository.</param>
    /// <param name="inspection">What the store holds.</param>
    /// <returns>The report.</returns>
    public static AcquireProgress AlreadyPresent(PinnedRepository repository, StoredModelInspection inspection)
    {
        ArgumentNullException.ThrowIfNull(inspection);
        return new AcquireProgress(
            AcquireProgressKind.AlreadyPresent, repository, null, 0L, 0L,
            inspection.TotalBytes, inspection.TotalBytes, inspection.Files.Count,
            inspection.LicenseId, inspection.LicenseSource, null);
    }

    /// <summary>
    /// A report that the Hub is being asked what the repository holds.
    /// </summary>
    /// <param name="repository">The repository.</param>
    /// <param name="reason">Why it is being downloaded, as the store's inspection put it.</param>
    /// <returns>The report.</returns>
    public static AcquireProgress Listing(PinnedRepository repository, string reason)
    {
        return new AcquireProgress(
            AcquireProgressKind.Listing, repository, null, 0L, 0L, 0L, 0L, 0, null, null, reason);
    }

    /// <summary>
    /// A report of what the Hub says the repository holds.
    /// </summary>
    /// <param name="listing">The listing.</param>
    /// <returns>The report.</returns>
    public static AcquireProgress Listed(RepositoryListing listing)
    {
        ArgumentNullException.ThrowIfNull(listing);
        return new AcquireProgress(
            AcquireProgressKind.Listed, listing.Repository, null, 0L, 0L, 0L, listing.TotalBytes,
            listing.FileCount, listing.LicenseId, listing.LicenseSource, null);
    }

    /// <summary>
    /// A report of something a person should know.
    /// </summary>
    /// <param name="repository">The repository.</param>
    /// <param name="message">What to tell them.</param>
    /// <returns>The report.</returns>
    public static AcquireProgress Notice(PinnedRepository repository, string message)
    {
        return new AcquireProgress(
            AcquireProgressKind.Notice, repository, null, 0L, 0L, 0L, 0L, 0, null, null, message);
    }

    /// <summary>The kind, the repository and the file, for a log line or a test failure.</summary>
    /// <returns>A one-line description.</returns>
    public override string ToString()
    {
        return Kind + " " + Repository.Repository
            + (FilePath == null ? string.Empty : " " + FilePath)
            + (Message == null ? string.Empty : ": " + Message);
    }
}
