using System;
using CodeBrix.Ollama.ModelManager;

namespace SpeechModelTester.ModelManagement;

/// <summary>
/// Turns the store's progress stream for one bundle pull into <see cref="AcquireProgress"/> reports: a
/// report when a file starts, its byte counts as they arrive, a report when it is finished, and the
/// running total across the whole repository.
/// </summary>
/// <remarks>
/// <para>
/// The store reports a bundle pull as "listing &lt;repository&gt;", then a stream of "pulling &lt;path&gt;"
/// reports per file, in the order the Hub listed them, each carrying that file's byte counts and ending with
/// one whose completed count equals its total; then "checking stored files", "writing manifest" and
/// "success". A file starts when the path changes and is finished when the next one starts or the store
/// moves on to checking.
/// </para>
/// <para>
/// The repository's total is the Hub's own listing, taken before the pull started; it grows if the files
/// turn out larger, so the running percentage never passes one hundred.
/// </para>
/// </remarks>
internal sealed class PullProgressTranslator
{
    /// <summary>The status prefix of a report about one file.</summary>
    internal const string PullingPrefix = "pulling ";

    /// <summary>The status of the step after the last file.</summary>
    internal const string CheckingStatus = "checking stored files";

    /// <summary>The status of the step that writes the manifest.</summary>
    internal const string WritingManifestStatus = "writing manifest";

    private readonly PinnedRepository _repository;
    private readonly IProgress<AcquireProgress> _progress;
    private long _totalBytes;
    private long _finishedBytes;
    private string _currentPath;
    private long _currentCompleted;
    private long _currentTotal;

    /// <summary>
    /// Starts translating one pull.
    /// </summary>
    /// <param name="repository">The repository being pulled.</param>
    /// <param name="expectedTotalBytes">The size the Hub listed for the whole repository.</param>
    /// <param name="fileCount">How many files the Hub listed.</param>
    /// <param name="progress">Where reports go, or <see langword="null"/> for nowhere.</param>
    public PullProgressTranslator(
        PinnedRepository repository,
        long expectedTotalBytes,
        int fileCount,
        IProgress<AcquireProgress> progress)
    {
        ArgumentNullException.ThrowIfNull(repository);
        _repository = repository;
        _totalBytes = Math.Max(0L, expectedTotalBytes);
        FileCount = fileCount;
        _progress = progress;
    }

    /// <summary>Gets how many files the Hub listed.</summary>
    public int FileCount { get; }

    /// <summary>Gets how many files have finished.</summary>
    public int FinishedFiles { get; private set; }

    /// <summary>Gets how many bytes have arrived across the whole repository.</summary>
    public long CompletedBytes
    {
        get { return _finishedBytes + _currentCompleted; }
    }

    /// <summary>Gets the size of the whole repository as it is known so far.</summary>
    public long TotalBytes
    {
        get { return _totalBytes; }
    }

    /// <summary>
    /// Takes one report from the store.
    /// </summary>
    /// <param name="report">The report.</param>
    public void Observe(PullProgress report)
    {
        if (report?.Status == null)
        {
            return;
        }

        string status = report.Status;
        if (status.StartsWith(PullingPrefix, StringComparison.Ordinal))
        {
            string path = status.Substring(PullingPrefix.Length);
            if (!string.Equals(path, _currentPath, StringComparison.Ordinal))
            {
                FinishCurrentFile();
                _currentPath = path;
                _currentCompleted = 0L;
                _currentTotal = Math.Max(0L, report.TotalBytes);
                Report(AcquireProgressKind.FileStarted, null);
            }

            _currentTotal = Math.Max(_currentTotal, report.TotalBytes);
            _currentCompleted = Math.Max(0L, report.CompletedBytes);
            _totalBytes = Math.Max(_totalBytes, _finishedBytes + _currentTotal);
            Report(AcquireProgressKind.FileProgress, null);
            return;
        }

        if (string.Equals(status, CheckingStatus, StringComparison.Ordinal)
            || string.Equals(status, WritingManifestStatus, StringComparison.Ordinal))
        {
            FinishCurrentFile();
            Report(AcquireProgressKind.Finishing, status);
        }

        // "listing <repository>" was already reported by the listing that came first, and "success" is
        // followed by the acquirer's own report that the repository is downloaded.
    }

    /// <summary>
    /// Finishes the file in flight, if there is one, which is what the end of the stream does too.
    /// </summary>
    public void Complete()
    {
        FinishCurrentFile();
    }

    /// <summary>
    /// Reports the file in flight as finished and adds it to the running total.
    /// </summary>
    private void FinishCurrentFile()
    {
        if (_currentPath == null)
        {
            return;
        }

        long size = Math.Max(_currentTotal, _currentCompleted);
        _currentCompleted = size;
        Report(AcquireProgressKind.FileFinished, null);

        _finishedBytes += size;
        _currentCompleted = 0L;
        _currentTotal = 0L;
        _currentPath = null;
        FinishedFiles++;
    }

    /// <summary>
    /// Sends one report about the file in flight.
    /// </summary>
    /// <param name="kind">What the report is about.</param>
    /// <param name="message">Words for a person, or <see langword="null"/>.</param>
    private void Report(AcquireProgressKind kind, string message)
    {
        _progress?.Report(new AcquireProgress(
            kind,
            _repository,
            _currentPath,
            _currentCompleted,
            _currentTotal,
            CompletedBytes,
            _totalBytes,
            FileCount,
            null,
            null,
            message));
    }
}
