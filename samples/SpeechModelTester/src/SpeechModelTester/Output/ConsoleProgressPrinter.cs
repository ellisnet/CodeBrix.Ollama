using System;
using System.IO;
using SpeechModelTester.ModelManagement;

namespace SpeechModelTester.Output;

/// <summary>
/// Writes the progress of obtaining and preparing a model as plain lines - one per event worth a line, and
/// a progress line at most once per interval - so that it reads the same in a terminal, in a log file and
/// through a pipe. Nothing is ever redrawn.
/// </summary>
/// <remarks>
/// Reports are expected one at a time, on the thread doing the work, which is how the acquirer and the
/// preparer make them; the printer is not safe for reports from several threads at once.
/// </remarks>
internal sealed class ConsoleProgressPrinter : IProgress<AcquireProgress>, IProgress<SetupProgress>
{
    /// <summary>How often a progress line is written while bytes are arriving, unless told otherwise.</summary>
    public static readonly TimeSpan DefaultInterval = TimeSpan.FromSeconds(1);

    private readonly TextWriter _output;
    private readonly TimeProvider _time;
    private readonly TimeSpan _interval;
    private long _repositoryStarted;
    private long _lastProgressLine;
    private string _lastSetupLine;

    /// <summary>
    /// Creates a printer.
    /// </summary>
    /// <param name="output">Where the lines go.</param>
    /// <param name="time">The clock the interval is measured on.</param>
    /// <param name="interval">The least time between two progress lines, or <see langword="null"/> for <see cref="DefaultInterval"/>.</param>
    /// <exception cref="ArgumentNullException">The writer or the clock is <see langword="null"/>.</exception>
    public ConsoleProgressPrinter(TextWriter output, TimeProvider time, TimeSpan? interval = null)
    {
        ArgumentNullException.ThrowIfNull(output);
        ArgumentNullException.ThrowIfNull(time);

        _output = output;
        _time = time;
        _interval = interval ?? DefaultInterval;
        _repositoryStarted = time.GetTimestamp();
        _lastProgressLine = _repositoryStarted;
    }

    /// <summary>
    /// Writes what one report from obtaining a model is worth.
    /// </summary>
    /// <param name="value">The report.</param>
    public void Report(AcquireProgress value)
    {
        if (value == null)
        {
            return;
        }

        PinnedRepository repository = value.Repository;
        string label = repository.Repository + " @ " + repository.ShortRevision;
        switch (value.Kind)
        {
            case AcquireProgressKind.AlreadyPresent:
                _output.WriteLine(
                    "  " + label + " is already in the store (" + value.FileCount + " files, "
                        + HumanFormat.Bytes(value.TotalBytes) + "); licence " + DescribeLicence(value));
                break;

            case AcquireProgressKind.Listing:
                _repositoryStarted = _time.GetTimestamp();
                _lastProgressLine = _repositoryStarted;
                _output.WriteLine(
                    "  " + label + " " + (value.Message ?? "is not in the store") + " - downloading "
                        + repository.Description);
                break;

            case AcquireProgressKind.Listed:
                _output.WriteLine(
                    "    " + value.FileCount + " files, " + HumanFormat.Bytes(value.TotalBytes) + "; licence "
                        + DescribeLicence(value));
                break;

            case AcquireProgressKind.Notice:
                _output.WriteLine("    note: " + value.Message);
                break;

            case AcquireProgressKind.FileStarted:
                _output.WriteLine("    file " + value.FilePath + " (" + HumanFormat.Bytes(value.FileTotalBytes) + ")");
                break;

            case AcquireProgressKind.FileProgress:
                WriteProgressLine(value);
                break;

            case AcquireProgressKind.Finishing:
                _output.WriteLine("    " + value.Message);
                break;

            case AcquireProgressKind.Downloaded:
                TimeSpan elapsed = _time.GetElapsedTime(_repositoryStarted);
                _output.WriteLine(
                    "    downloaded " + value.FileCount + " files, " + HumanFormat.Bytes(value.TotalBytes) + " in "
                        + HumanFormat.Duration(elapsed) + " (" + HumanFormat.Rate(value.TotalBytes, elapsed) + ")");
                break;
        }
    }

    /// <summary>
    /// Writes what one report from the one-time setup is worth: a line whenever the step or its status
    /// changes, and a progress line at most once per interval while the same status counts bytes.
    /// </summary>
    /// <param name="value">The report.</param>
    public void Report(SetupProgress value)
    {
        if (value == null)
        {
            return;
        }

        string line = value.ToString();
        if (!string.Equals(line, _lastSetupLine, StringComparison.Ordinal))
        {
            _lastSetupLine = line;
            _lastProgressLine = _time.GetTimestamp();
            _output.WriteLine("  " + line);
            return;
        }

        if (value.TotalBytes > 0L && _time.GetElapsedTime(_lastProgressLine) >= _interval)
        {
            _lastProgressLine = _time.GetTimestamp();
            _output.WriteLine(
                "    " + HumanFormat.Percent(value.Percent) + "  " + HumanFormat.Bytes(value.CompletedBytes) + " of "
                    + HumanFormat.Bytes(value.TotalBytes));
        }
    }

    /// <summary>
    /// Writes a progress line for the file in flight, when the interval has passed and the file is not
    /// already complete (its next line, or the summary of the repository, says that).
    /// </summary>
    /// <param name="value">The report.</param>
    private void WriteProgressLine(AcquireProgress value)
    {
        bool fileComplete = value.FileTotalBytes > 0L && value.FileCompletedBytes >= value.FileTotalBytes;
        if (fileComplete || _time.GetElapsedTime(_lastProgressLine) < _interval)
        {
            return;
        }

        _lastProgressLine = _time.GetTimestamp();
        TimeSpan elapsed = _time.GetElapsedTime(_repositoryStarted);
        _output.WriteLine(
            "      " + HumanFormat.Percent(value.FilePercent) + " of " + value.FilePath
                + "  |  repository " + HumanFormat.Percent(value.Percent) + ", "
                + HumanFormat.Bytes(value.CompletedBytes) + " of " + HumanFormat.Bytes(value.TotalBytes)
                + ", " + HumanFormat.Rate(value.CompletedBytes, elapsed));
    }

    /// <summary>
    /// The licence a report carries, as a phrase.
    /// </summary>
    /// <param name="value">The report.</param>
    /// <returns>For example "apache-2.0 (stated at https://huggingface.co/...)" or "none stated".</returns>
    private static string DescribeLicence(AcquireProgress value)
    {
        if (string.IsNullOrWhiteSpace(value.LicenseId))
        {
            return string.IsNullOrWhiteSpace(value.LicenseSource)
                ? "none stated"
                : "not named; read " + value.LicenseSource;
        }

        return string.IsNullOrWhiteSpace(value.LicenseSource)
            ? value.LicenseId
            : value.LicenseId + " (stated at " + value.LicenseSource + ")";
    }
}
