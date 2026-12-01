using System;
using System.IO;
using System.Linq;
using SilverAssertions;
using SpeechModelTester.ModelManagement;
using SpeechModelTester.Output;
using Xunit;

namespace SpeechModelTester.Tests;

/// <summary>
/// The progress lines: one per event worth a line, a progress line at most once a second, nothing redrawn -
/// so that they read the same in a terminal, a log and a pipe.
/// </summary>
public class ConsoleProgressPrinterTests
{
    /// <summary>A repository already in the store is one line with its size and its licence.</summary>
    [Fact]
    public void Report_writes_one_line_for_a_repository_already_in_the_store()
    {
        //Arrange
        var output = new StringWriter();
        var printer = new ConsoleProgressPrinter(output, new ManualTimeProvider());
        PinnedRepository snac = SpeechModelCatalog.Snac24Khz;
        AcquireProgress report = new AcquireProgress(
            AcquireProgressKind.AlreadyPresent, snac, null, 0L, 0L, 79_492_441L, 79_492_441L, 4,
            "mit", "https://huggingface.co/hubertsiuzdak/snac_24khz", null);

        //Act
        printer.Report(report);

        //Assert
        output.ToString().Should().Be(
            "  hubertsiuzdak/snac_24khz @ d73ad176a121 is already in the store (4 files, 79.5 MB); licence mit "
                + "(stated at https://huggingface.co/hubertsiuzdak/snac_24khz)" + Environment.NewLine);
    }

    /// <summary>
    /// A download is a line for the listing, a line per file, progress lines no more than once per second
    /// however often bytes arrive, and a closing line with the size and the time.
    /// </summary>
    [Fact]
    public void Report_writes_a_line_per_file_and_throttles_the_progress_lines()
    {
        //Arrange
        var output = new StringWriter();
        var time = new ManualTimeProvider();
        var printer = new ConsoleProgressPrinter(output, time);
        PinnedRepository repository = SpeechModelCatalog.Snac24Khz;

        //Act
        printer.Report(AcquireProgress.Listing(repository, "is not in the store"));
        printer.Report(AcquireProgress.Listed(new RepositoryListing(
            repository, repository.Revision, 2, 1_000_000L, "mit", "https://huggingface.co/hubertsiuzdak/snac_24khz")));
        printer.Report(File(AcquireProgressKind.FileStarted, repository, "config.json", 0L, 300L, 0L));
        printer.Report(File(AcquireProgressKind.FileProgress, repository, "config.json", 300L, 300L, 300L));
        printer.Report(File(AcquireProgressKind.FileFinished, repository, "config.json", 300L, 300L, 300L));
        printer.Report(File(AcquireProgressKind.FileStarted, repository, "pytorch_model.bin", 0L, 999_700L, 300L));
        for (int step = 1; step <= 40; step++)
        {
            time.Advance(TimeSpan.FromMilliseconds(100));
            long done = step * 20_000L;
            printer.Report(File(AcquireProgressKind.FileProgress, repository, "pytorch_model.bin", done, 999_700L, 300L + done));
        }
        printer.Report(File(AcquireProgressKind.FileProgress, repository, "pytorch_model.bin", 999_700L, 999_700L, 1_000_000L));
        printer.Report(new AcquireProgress(
            AcquireProgressKind.Finishing, repository, null, 0L, 0L, 1_000_000L, 1_000_000L, 2, null, null, "checking stored files"));
        printer.Report(new AcquireProgress(
            AcquireProgressKind.Downloaded, repository, null, 0L, 0L, 1_000_000L, 1_000_000L, 2, "mit", null, null));

        //Assert
        string[] lines = output.ToString().Split(Environment.NewLine, StringSplitOptions.RemoveEmptyEntries);
        lines[0].Should().Be("  hubertsiuzdak/snac_24khz @ d73ad176a121 is not in the store - downloading SNAC 24 kHz audio codec");
        lines[1].Should().Be("    2 files, 1.00 MB; licence mit (stated at https://huggingface.co/hubertsiuzdak/snac_24khz)");
        lines[2].Should().Be("    file config.json (300 bytes)");
        lines[3].Should().Be("    file pytorch_model.bin (1.00 MB)");

        string[] progress = lines.Where(line => line.StartsWith("      ", StringComparison.Ordinal)).ToArray();
        progress.Should().HaveCount(4);
        progress[0].Should().Be("      20.0% of pytorch_model.bin  |  repository 20.0%, 200 KB of 1.00 MB, 200 KB/s");

        lines[lines.Length - 2].Should().Be("    checking stored files");
        lines[lines.Length - 1].Should().Be("    downloaded 2 files, 1.00 MB in 4.00 s (250 KB/s)");
    }

    /// <summary>A notice is a line of its own.</summary>
    [Fact]
    public void Report_writes_a_notice()
    {
        //Arrange
        var output = new StringWriter();
        var printer = new ConsoleProgressPrinter(output, new ManualTimeProvider());

        //Act
        printer.Report(AcquireProgress.Notice(SpeechModelCatalog.Snac24Khz, "the licence changed"));

        //Assert
        output.ToString().Should().Be("    note: the licence changed" + Environment.NewLine);
    }

    /// <summary>The setup's reports are a line whenever the step or its status changes, and throttled progress in between.</summary>
    [Fact]
    public void Report_writes_setup_lines_when_the_status_changes()
    {
        //Arrange
        var output = new StringWriter();
        var time = new ManualTimeProvider();
        var printer = new ConsoleProgressPrinter(output, time);

        //Act
        printer.Report(new SetupProgress("converting maya1 to GGUF", "reading checkpoint", 0L, 0L));
        printer.Report(new SetupProgress("converting maya1 to GGUF", "reading checkpoint", 0L, 0L));
        printer.Report(new SetupProgress("converting maya1 to GGUF", "writing gguf", 0L, 1000L));
        time.Advance(TimeSpan.FromSeconds(0.5));
        printer.Report(new SetupProgress("converting maya1 to GGUF", "writing gguf", 100L, 1000L));
        time.Advance(TimeSpan.FromSeconds(0.6));
        printer.Report(new SetupProgress("converting maya1 to GGUF", "writing gguf", 500L, 1000L));

        //Assert
        string[] lines = output.ToString().Split(Environment.NewLine, StringSplitOptions.RemoveEmptyEntries);
        lines.Should().Equal(
            "  converting maya1 to GGUF: reading checkpoint",
            "  converting maya1 to GGUF: writing gguf",
            "    50.0%  500 bytes of 1.00 KB");
    }

    /// <summary>
    /// A report about one file.
    /// </summary>
    private static AcquireProgress File(
        AcquireProgressKind kind,
        PinnedRepository repository,
        string path,
        long fileCompleted,
        long fileTotal,
        long completed)
    {
        return new AcquireProgress(kind, repository, path, fileCompleted, fileTotal, completed, 1_000_000L, 2, null, null, null);
    }
}
