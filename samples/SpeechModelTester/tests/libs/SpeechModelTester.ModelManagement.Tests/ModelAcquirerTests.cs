using System;
using System.Collections.Generic;
using System.Linq;
using System.Net.Http;
using System.Threading;
using System.Threading.Tasks;
using CodeBrix.Ollama.ModelManager;
using SilverAssertions;
using Xunit;

namespace SpeechModelTester.ModelManagement.Tests;

/// <summary>
/// Obtaining a model, against a store that exists only in memory behind the <see cref="IBundleStore"/> seam.
/// Nothing here reaches the network or the disk.
/// </summary>
public class ModelAcquirerTests
{
    /// <summary>
    /// A model that is already in the store costs no listing and no pull, whatever "allowDownload" says,
    /// and reports each repository as already there.
    /// </summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task AcquireAsync_requests_nothing_when_everything_is_already_present(bool allowDownload)
    {
        //Arrange
        var store = new FakeBundleStore("/fake/store");
        store.AddPresent(SpeechModelCatalog.Maya1SpeechModel);
        store.AddPresent(SpeechModelCatalog.Snac24Khz);
        var progress = new RecordingProgress<AcquireProgress>();
        var acquirer = new ModelAcquirer(store);

        //Act
        AcquiredModel acquired = await acquirer.AcquireAsync(
            SpeechModelCatalog.Maya1, allowDownload, progress, TestContext.Current.CancellationToken);

        //Assert
        store.ListCalls.Should().Be(0);
        store.Pulled.Should().BeEmpty();
        acquired.Model.Should().BeSameAs(SpeechModelCatalog.Maya1);
        acquired.StoreDirectory.Should().Be("/fake/store");
        acquired.DownloadedAny.Should().BeFalse();
        acquired.Repositories.Should().HaveCount(2);
        acquired.Repositories[0].Repository.Should().BeSameAs(SpeechModelCatalog.Maya1SpeechModel);
        acquired.Repositories[0].WasDownloaded.Should().BeFalse();
        acquired.Repositories[0].FindFile("model.safetensors").Should().NotBeNull();
        acquired.FindRepository(ComponentRoles.AudioCodec).Repository.Should().BeSameAs(SpeechModelCatalog.Snac24Khz);
        progress.Reports.Select(report => report.Kind).Should()
            .Equal(AcquireProgressKind.AlreadyPresent, AcquireProgressKind.AlreadyPresent);
        progress.Reports[0].LicenseId.Should().Be("apache-2.0");
    }

    /// <summary>
    /// With downloading not allowed, a missing model is a refusal that names EVERY missing repository, its
    /// commit and its store name - and nothing is listed or pulled.
    /// </summary>
    [Fact]
    public async Task AcquireAsync_refuses_and_names_everything_missing_when_download_is_not_allowed()
    {
        //Arrange
        var store = new FakeBundleStore("/fake/store");
        var acquirer = new ModelAcquirer(store);

        //Act
        Func<Task> act = () => acquirer.AcquireAsync(
            SpeechModelCatalog.Maya1, false, null, TestContext.Current.CancellationToken);

        //Assert
        ModelManagementException thrown = (await act.Should().ThrowAsync<ModelManagementException>()).Which;
        thrown.Failure.Should().Be(ModelManagementFailure.ModelMissing);
        thrown.Repositories.Should().Equal(SpeechModelCatalog.Maya1SpeechModel, SpeechModelCatalog.Snac24Khz);
        thrown.Message.Should().Contain("\"allowDownload\" is false");
        thrown.Message.Should().Contain("maya-research/maya1 at commit b1b9b38ca9decbfcfd6c98ea93dd502bfd0f9572");
        thrown.Message.Should().Contain("hf.co/maya-research/maya1:b1b9b38ca9decbfcfd6c98ea93dd502bfd0f9572 is not in the store");
        thrown.Message.Should().Contain("hubertsiuzdak/snac_24khz at commit d73ad176a12188fcf4f360ba3bf2c2fbbe8f58ec");
        thrown.Message.Should().Contain("6.66 GB");
        thrown.Message.Should().Contain("Set \"allowDownload\": true");
        store.ListCalls.Should().Be(0);
        store.Pulled.Should().BeEmpty();
    }

    /// <summary>When only part of a model is missing, only that part is named.</summary>
    [Fact]
    public async Task AcquireAsync_names_only_what_is_missing()
    {
        //Arrange
        var store = new FakeBundleStore("/fake/store");
        store.AddPresent(SpeechModelCatalog.Maya1SpeechModel);
        var acquirer = new ModelAcquirer(store);

        //Act
        Func<Task> act = () => acquirer.AcquireAsync(
            SpeechModelCatalog.Maya1, false, null, TestContext.Current.CancellationToken);

        //Assert
        ModelManagementException thrown = (await act.Should().ThrowAsync<ModelManagementException>()).Which;
        thrown.Repositories.Should().Equal(SpeechModelCatalog.Snac24Khz);
        thrown.Message.Should().Contain("hubertsiuzdak/snac_24khz");
        thrown.Message.Should().NotContain("maya-research/maya1 at commit");
    }

    /// <summary>A repository at another commit, or a damaged one, counts as missing and says why.</summary>
    [Fact]
    public async Task AcquireAsync_counts_a_repository_at_another_commit_as_missing()
    {
        //Arrange
        var store = new FakeBundleStore("/fake/store");
        store.AddPresent(SpeechModelCatalog.Maya1SpeechModel);
        store.Set(new StoredModelInspection(
            SpeechModelCatalog.Snac24Khz.StoreName,
            StoredModelState.WrongRevision,
            "is in the store, but its record names commit ffff rather than the pin",
            "ffff",
            null,
            null,
            null,
            null,
            null,
            0L));
        var acquirer = new ModelAcquirer(store);

        //Act
        Func<Task> act = () => acquirer.AcquireAsync(
            SpeechModelCatalog.Maya1, false, null, TestContext.Current.CancellationToken);

        //Assert
        ModelManagementException thrown = (await act.Should().ThrowAsync<ModelManagementException>()).Which;
        thrown.Failure.Should().Be(ModelManagementFailure.ModelMissing);
        thrown.Message.Should().Contain("its record names commit ffff");
    }

    /// <summary>
    /// With downloading allowed, what is missing is listed and pulled - and only that - with a report for
    /// each file and a running total that ends at the whole repository.
    /// </summary>
    [Fact]
    public async Task AcquireAsync_downloads_only_what_is_missing_and_reports_each_file()
    {
        //Arrange
        var store = new FakeBundleStore("/fake/store");
        store.AddPresent(SpeechModelCatalog.Maya1SpeechModel);
        var progress = new RecordingProgress<AcquireProgress>();
        var acquirer = new ModelAcquirer(store);

        //Act
        AcquiredModel acquired = await acquirer.AcquireAsync(
            SpeechModelCatalog.Maya1, true, progress, TestContext.Current.CancellationToken);

        //Assert
        store.Pulled.Should().Equal(SpeechModelCatalog.Snac24Khz);
        store.ListCalls.Should().Be(1);
        acquired.DownloadedAny.Should().BeTrue();
        acquired.Repositories[0].WasDownloaded.Should().BeFalse();
        acquired.Repositories[1].WasDownloaded.Should().BeTrue();

        IReadOnlyList<AcquireProgress> reports = progress.Reports;
        reports[0].Kind.Should().Be(AcquireProgressKind.AlreadyPresent);
        reports[1].Kind.Should().Be(AcquireProgressKind.Listing);
        reports[1].Message.Should().Be("is not in the store");
        reports[2].Kind.Should().Be(AcquireProgressKind.Listed);
        reports[2].FileCount.Should().Be(2);
        reports[2].LicenseId.Should().Be("mit");

        reports.Where(report => report.Kind == AcquireProgressKind.FileStarted)
            .Select(report => report.FilePath).Should().Equal("config.json", "model.safetensors");
        reports.Count(report => report.Kind == AcquireProgressKind.FileFinished).Should().Be(2);
        reports.Where(report => report.Kind == AcquireProgressKind.Finishing)
            .Select(report => report.Message).Should().Equal("checking stored files", "writing manifest");

        AcquireProgress last = reports[reports.Count - 1];
        last.Kind.Should().Be(AcquireProgressKind.Downloaded);
        last.Repository.Should().BeSameAs(SpeechModelCatalog.Snac24Khz);
        last.FileCount.Should().Be(2);

        long previous = -1L;
        foreach (AcquireProgress report in reports.Where(report => report.Kind == AcquireProgressKind.FileProgress))
        {
            report.CompletedBytes.Should().BeGreaterThanOrEqualTo(previous);
            report.CompletedBytes.Should().BeLessThanOrEqualTo(report.TotalBytes);
            previous = report.CompletedBytes;
        }
        previous.Should().Be(FakeBundleStore.ConfigBytes + FakeBundleStore.WeightsBytes);
    }

    /// <summary>A licence that is no longer the one the pin recorded is reported, and the download goes on.</summary>
    [Fact]
    public async Task AcquireAsync_reports_a_licence_that_differs_from_the_pin()
    {
        //Arrange
        var store = new FakeBundleStore("/fake/store") { ListedLicenseId = "other-licence" };
        var progress = new RecordingProgress<AcquireProgress>();
        var acquirer = new ModelAcquirer(store);

        //Act
        await acquirer.AcquireAsync(SpeechModelCatalog.VoxCpm2, true, progress, TestContext.Current.CancellationToken);

        //Assert
        AcquireProgress notice = progress.Reports.Single(report => report.Kind == AcquireProgressKind.Notice);
        notice.Message.Should().Contain("other-licence");
        notice.Message.Should().Contain("apache-2.0");
        store.Pulled.Should().HaveCount(1);
    }

    /// <summary>A pull the Hub refuses is a download failure that keeps the store's own exception.</summary>
    [Fact]
    public async Task AcquireAsync_reports_a_refused_pull_as_a_download_failure()
    {
        //Arrange
        var refusal = new RegistryException("the Hugging Face Hub answered 503", System.Net.HttpStatusCode.ServiceUnavailable, null);
        var store = new FakeBundleStore("/fake/store") { PullFailure = refusal };
        var acquirer = new ModelAcquirer(store);

        //Act
        Func<Task> act = () => acquirer.AcquireAsync(
            SpeechModelCatalog.VoxCpm2, true, null, TestContext.Current.CancellationToken);

        //Assert
        ModelManagementException thrown = (await act.Should().ThrowAsync<ModelManagementException>()).Which;
        thrown.Failure.Should().Be(ModelManagementFailure.DownloadFailed);
        thrown.InnerException.Should().BeSameAs(refusal);
        thrown.Message.Should().Contain("openbmb/VoxCPM2");
        thrown.Message.Should().Contain("503");
        thrown.Repositories.Should().Equal(SpeechModelCatalog.VoxCpm2SpeechModel);
    }

    /// <summary>A network that cannot be reached while listing is a download failure too.</summary>
    [Fact]
    public async Task AcquireAsync_reports_an_unreachable_network_as_a_download_failure()
    {
        //Arrange
        var store = new FakeBundleStore("/fake/store") { ListFailure = new HttpRequestException("no route to host") };
        var acquirer = new ModelAcquirer(store);

        //Act
        Func<Task> act = () => acquirer.AcquireAsync(
            SpeechModelCatalog.VoxCpm2, true, null, TestContext.Current.CancellationToken);

        //Assert
        ModelManagementException thrown = (await act.Should().ThrowAsync<ModelManagementException>()).Which;
        thrown.Failure.Should().Be(ModelManagementFailure.DownloadFailed);
        thrown.Message.Should().Contain("no route to host");
        store.Pulled.Should().BeEmpty();
    }

    /// <summary>A pull that finishes but leaves the store without the repository is not a success.</summary>
    [Fact]
    public async Task AcquireAsync_fails_when_the_store_still_lacks_the_repository_after_a_pull()
    {
        //Arrange
        var store = new FakeBundleStore("/fake/store") { PullLeavesItMissing = true };
        var acquirer = new ModelAcquirer(store);

        //Act
        Func<Task> act = () => acquirer.AcquireAsync(
            SpeechModelCatalog.VoxCpm2, true, null, TestContext.Current.CancellationToken);

        //Assert
        ModelManagementException thrown = (await act.Should().ThrowAsync<ModelManagementException>()).Which;
        thrown.Failure.Should().Be(ModelManagementFailure.DownloadFailed);
        thrown.Message.Should().Contain("was downloaded, but");
    }

    /// <summary>Cancelling is not wrapped: it comes out as itself.</summary>
    [Fact]
    public async Task AcquireAsync_lets_a_cancellation_through_unwrapped()
    {
        //Arrange
        var store = new FakeBundleStore("/fake/store");
        var acquirer = new ModelAcquirer(store);
        using var cancellation = new CancellationTokenSource();
        await cancellation.CancelAsync();

        //Act
        Func<Task> act = () => acquirer.AcquireAsync(SpeechModelCatalog.VoxCpm2, true, null, cancellation.Token);

        //Assert
        await act.Should().ThrowAsync<OperationCanceledException>();
        store.Pulled.Should().BeEmpty();
    }
}
