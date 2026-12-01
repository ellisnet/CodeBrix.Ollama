using System.Collections.Generic;
using System.Linq;
using CodeBrix.Ollama.ModelManager;
using SilverAssertions;
using Xunit;

namespace SpeechModelTester.ModelManagement.Tests;

/// <summary>How the store's own progress stream for a bundle pull becomes one report per file and a running total.</summary>
public class PullProgressTranslatorTests
{
    /// <summary>Each file starts when its path first appears and finishes when the next one starts.</summary>
    [Fact]
    public void Observe_starts_and_finishes_each_file_and_keeps_a_running_total()
    {
        //Arrange
        var progress = new RecordingProgress<AcquireProgress>();
        var translator = new PullProgressTranslator(SpeechModelCatalog.Snac24Khz, 110L, 2, progress);

        //Act
        translator.Observe(new PullProgress("listing hubertsiuzdak/snac_24khz"));
        translator.Observe(new PullProgress("pulling config.json", null, 10L, 10L));
        translator.Observe(new PullProgress("pulling pytorch_model.bin", null, 100L, 30L));
        translator.Observe(new PullProgress("pulling pytorch_model.bin", null, 100L, 100L));
        translator.Observe(new PullProgress("checking stored files"));
        translator.Observe(new PullProgress("writing manifest"));
        translator.Observe(new PullProgress("success"));
        translator.Complete();

        //Assert
        IReadOnlyList<AcquireProgress> reports = progress.Reports;
        reports.Select(report => report.Kind).Should().Equal(
            AcquireProgressKind.FileStarted,
            AcquireProgressKind.FileProgress,
            AcquireProgressKind.FileFinished,
            AcquireProgressKind.FileStarted,
            AcquireProgressKind.FileProgress,
            AcquireProgressKind.FileProgress,
            AcquireProgressKind.FileFinished,
            AcquireProgressKind.Finishing,
            AcquireProgressKind.Finishing);

        reports[4].FilePath.Should().Be("pytorch_model.bin");
        reports[4].FileCompletedBytes.Should().Be(30L);
        reports[4].CompletedBytes.Should().Be(40L);
        reports[4].TotalBytes.Should().Be(110L);
        reports[4].Percent.Should().BeApproximately(100d * 40 / 110, 0.0001);
        translator.FinishedFiles.Should().Be(2);
        translator.CompletedBytes.Should().Be(110L);
    }

    /// <summary>A file larger than the listing said grows the total, so the percentage never passes one hundred.</summary>
    [Fact]
    public void Observe_grows_the_total_when_a_file_is_larger_than_listed()
    {
        //Arrange
        var progress = new RecordingProgress<AcquireProgress>();
        var translator = new PullProgressTranslator(SpeechModelCatalog.Snac24Khz, 50L, 1, progress);

        //Act
        translator.Observe(new PullProgress("pulling weights.bin", null, 80L, 80L));
        translator.Complete();

        //Assert
        translator.TotalBytes.Should().Be(80L);
        progress.Reports.All(report => report.Percent <= 100d).Should().BeTrue();
    }

    /// <summary>A report with no status, and the end of a stream with no file in flight, change nothing.</summary>
    [Fact]
    public void Observe_ignores_what_it_cannot_use()
    {
        //Arrange
        var progress = new RecordingProgress<AcquireProgress>();
        var translator = new PullProgressTranslator(SpeechModelCatalog.Snac24Khz, 50L, 1, progress);

        //Act
        translator.Observe(null);
        translator.Observe(new PullProgress(null));
        translator.Complete();

        //Assert
        progress.Reports.Should().BeEmpty();
        translator.FinishedFiles.Should().Be(0);
    }
}
