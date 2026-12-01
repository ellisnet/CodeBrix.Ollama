using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using CodeBrix.Ollama.ModelManager;
using SilverAssertions;
using Xunit;

namespace SpeechModelTester.ModelManagement.Tests;

/// <summary>
/// The real store - CodeBrix.Ollama.ModelManager's own bundle pull - against a Hub that exists only in
/// memory and a store folder under the system temporary directory that is thrown away afterwards. Nothing
/// here reaches the network, and every file is a few bytes.
/// </summary>
public class ModelStoreBundleStoreTests
{
    /// <summary>Looking a name up in a store folder that does not exist finds nothing and creates nothing.</summary>
    [Fact]
    public async Task InspectAsync_finds_nothing_and_creates_nothing_when_the_folder_does_not_exist()
    {
        //Arrange
        using var folder = new TempDirectory();
        string storeDirectory = folder.Combine("store");
        using var store = new ModelStoreBundleStore(storeDirectory, new InMemoryHubHandler());

        //Act
        StoredModelInspection inspection = await store.InspectAsync(
            TinySpeechModel.Speech.StoreName, TinySpeechModel.SpeechCommit, TestContext.Current.CancellationToken);

        //Assert
        inspection.State.Should().Be(StoredModelState.Missing);
        inspection.Detail.Should().Contain("does not exist yet");
        Directory.Exists(storeDirectory).Should().BeFalse();
    }

    /// <summary>Looking a name up in an empty store folder finds nothing and leaves the folder empty.</summary>
    [Fact]
    public async Task InspectAsync_finds_nothing_and_writes_nothing_in_an_empty_folder()
    {
        //Arrange
        using var folder = new TempDirectory();
        using var store = new ModelStoreBundleStore(folder.Path, new InMemoryHubHandler());

        //Act
        StoredModelInspection inspection = await store.InspectAsync(
            TinySpeechModel.Speech.StoreName, TinySpeechModel.SpeechCommit, TestContext.Current.CancellationToken);

        //Assert
        inspection.State.Should().Be(StoredModelState.Missing);
        inspection.Detail.Should().Be("is not in the store");
        Directory.EnumerateFileSystemEntries(folder.Path).Should().BeEmpty();
    }

    /// <summary>A listing asks the Hub for the pinned commit, and reports the files, the bytes and the licence.</summary>
    [Fact]
    public async Task ListAsync_reports_the_files_the_bytes_and_the_licence_of_the_pinned_commit()
    {
        //Arrange
        using var folder = new TempDirectory();
        InMemoryHubHandler hub = TinySpeechModel.CreateHub();
        using var store = new ModelStoreBundleStore(folder.Path, hub);

        //Act
        RepositoryListing listing = await store.ListAsync(TinySpeechModel.Speech, TestContext.Current.CancellationToken);

        //Assert
        listing.ResolvedRevision.Should().Be(TinySpeechModel.SpeechCommit);
        listing.FileCount.Should().Be(3);
        listing.TotalBytes.Should().BeGreaterThan(TinySpeechModel.SpeechWeights.Length);
        listing.LicenseId.Should().Be("apache-2.0");
        hub.Requests.Should().Contain(request => request.Contains("/revision/" + TinySpeechModel.SpeechCommit));
        Directory.EnumerateFileSystemEntries(folder.Path).Should().BeEmpty();
    }

    /// <summary>
    /// A pull puts every file in the store under the pinned name, and the store's record names the pinned
    /// commit - which is what makes the repository count as present at its pin.
    /// </summary>
    [Fact]
    public async Task PullAsync_stores_the_repository_at_its_pinned_commit()
    {
        //Arrange
        using var folder = new TempDirectory();
        InMemoryHubHandler hub = TinySpeechModel.CreateHub();
        using var store = new ModelStoreBundleStore(folder.Path, hub);

        //Act
        var statuses = new List<string>();
        await foreach (PullProgress report in store.PullAsync(TinySpeechModel.Speech, TestContext.Current.CancellationToken))
        {
            statuses.Add(report.Status);
        }
        StoredModelInspection inspection = await store.InspectAsync(
            TinySpeechModel.Speech.StoreName, TinySpeechModel.SpeechCommit, TestContext.Current.CancellationToken);

        //Assert
        statuses[statuses.Count - 1].Should().Be("success");
        inspection.State.Should().Be(StoredModelState.Present);
        inspection.RecordedRevision.Should().Be(TinySpeechModel.SpeechCommit);
        inspection.LicenseId.Should().Be("apache-2.0");
        inspection.ModelPath.Should().BeNull();
        inspection.Files.Select(file => file.Name).Should()
            .BeEquivalentTo(new[] { "config.json", "tokenizer/tokenizer.json", "model.safetensors" });

        StoredFile weights = inspection.Files.Single(file => file.Name == "model.safetensors");
        weights.Size.Should().Be(TinySpeechModel.SpeechWeights.Length);
        File.ReadAllBytes(weights.Path).Should().Equal(TinySpeechModel.SpeechWeights);
        weights.Path.Should().StartWith(Path.Combine(folder.Path, "blobs"));
    }

    /// <summary>
    /// The whole acquire against the real store: the first run downloads both repositories; the second,
    /// with downloading not allowed, finds them at their pins and asks the Hub nothing at all.
    /// </summary>
    [Fact]
    public async Task AcquireAsync_downloads_once_and_then_finds_the_model_without_a_request()
    {
        //Arrange
        using var folder = new TempDirectory();
        InMemoryHubHandler hub = TinySpeechModel.CreateHub();

        //Act
        AcquiredModel first;
        using (var store = new ModelStoreBundleStore(folder.Path, hub))
        {
            first = await new ModelAcquirer(store).AcquireAsync(
                TinySpeechModel.Model, true, null, TestContext.Current.CancellationToken);
        }
        hub.ClearRequests();

        var progress = new RecordingProgress<AcquireProgress>();
        AcquiredModel second;
        using (var store = new ModelStoreBundleStore(folder.Path, hub))
        {
            second = await new ModelAcquirer(store).AcquireAsync(
                TinySpeechModel.Model, false, progress, TestContext.Current.CancellationToken);
        }

        //Assert
        first.Repositories.All(repository => repository.WasDownloaded).Should().BeTrue();
        second.DownloadedAny.Should().BeFalse();
        hub.Requests.Should().BeEmpty();
        progress.Reports.Select(report => report.Kind).Should()
            .Equal(AcquireProgressKind.AlreadyPresent, AcquireProgressKind.AlreadyPresent);
        second.FindRepository(ComponentRoles.AudioCodec).FindFile("pytorch_model.bin").Size
            .Should().Be(TinySpeechModel.CodecWeights.Length);
    }

    /// <summary>
    /// A GGUF model stored as two files - the way the store keeps a Qwen3-TTS conversion: the talker as its
    /// weights layer and the code predictor and decoder as a projector layer - is present, and the inspection
    /// hands back both paths: the weights file and the projector.
    /// </summary>
    [Fact]
    public async Task InspectAsync_hands_back_a_gguf_models_weights_file_and_its_projector()
    {
        //Arrange
        using var folder = new TempDirectory();
        string talker = folder.Combine("talker.gguf");
        string projector = folder.Combine("projector.gguf");
        TinyGguf.Write(talker, ("general.architecture", "qwen3tts"), ("general.type", "model"));
        TinyGguf.Write(projector, ("general.architecture", "clip"), ("general.type", "mmproj"));
        using var store = new ModelStoreBundleStore(folder.Combine("store"), new InMemoryHubHandler());
        string name = TinySpeechModel.Speech.StoreName + "-gguf";
        await store.Store.CreateAsync(
            name, Modelfile.Parse("FROM " + talker + "\nFROM " + projector + "\n"), null, TestContext.Current.CancellationToken);

        //Act
        StoredModelInspection inspection = await store.InspectAsync(name, null, TestContext.Current.CancellationToken);

        //Assert
        inspection.State.Should().Be(StoredModelState.Present);
        inspection.Format.Should().Be("gguf");
        inspection.Files.Should().BeEmpty();
        inspection.ModelPath.Should().NotBeNull();
        File.ReadAllBytes(inspection.ModelPath).Should().Equal(File.ReadAllBytes(talker));
        inspection.ProjectorPaths.Should().HaveCount(1);
        File.ReadAllBytes(inspection.ProjectorPaths[0]).Should().Equal(File.ReadAllBytes(projector));
    }

    /// <summary>A file of a stored repository that has gone missing makes it incomplete, and names the file.</summary>
    [Fact]
    public async Task InspectAsync_reports_a_missing_file_as_incomplete()
    {
        //Arrange
        using var folder = new TempDirectory();
        using var store = new ModelStoreBundleStore(folder.Path, TinySpeechModel.CreateHub());
        await foreach (PullProgress _ in store.PullAsync(TinySpeechModel.Codec, TestContext.Current.CancellationToken))
        {
        }
        StoredModelInspection before = await store.InspectAsync(
            TinySpeechModel.Codec.StoreName, TinySpeechModel.CodecCommit, TestContext.Current.CancellationToken);
        File.Delete(before.Files.Single(file => file.Name == "pytorch_model.bin").Path);

        //Act
        StoredModelInspection after = await store.InspectAsync(
            TinySpeechModel.Codec.StoreName, TinySpeechModel.CodecCommit, TestContext.Current.CancellationToken);

        //Assert
        after.State.Should().Be(StoredModelState.Incomplete);
        after.Detail.Should().Contain("pytorch_model.bin");
        after.Detail.Should().Contain("missing");
    }

    /// <summary>
    /// A folder imported under the pinned name records no commit, so it is not the pin - but the same model
    /// looked up without a pin, as a derived model is, is present.
    /// </summary>
    [Fact]
    public async Task InspectAsync_does_not_take_an_imported_folder_for_the_pinned_commit()
    {
        //Arrange
        using var folder = new TempDirectory();
        string source = folder.Combine("source");
        Directory.CreateDirectory(source);
        File.WriteAllText(Path.Combine(source, "config.json"), "{}");
        string storeDirectory = folder.Combine("store");
        using var store = new ModelStoreBundleStore(storeDirectory, new InMemoryHubHandler());
        await store.Store.ImportBundleAsync(
            TinySpeechModel.Speech.StoreName, source, null, TestContext.Current.CancellationToken);

        //Act
        StoredModelInspection pinned = await store.InspectAsync(
            TinySpeechModel.Speech.StoreName, TinySpeechModel.SpeechCommit, TestContext.Current.CancellationToken);
        StoredModelInspection unpinned = await store.InspectAsync(
            TinySpeechModel.Speech.StoreName, null, TestContext.Current.CancellationToken);

        //Assert
        pinned.State.Should().Be(StoredModelState.WrongRevision);
        pinned.Detail.Should().Contain("names no commit");
        unpinned.State.Should().Be(StoredModelState.Present);
        unpinned.Files.Single().Name.Should().Be("config.json");
    }

    /// <summary>A pin the Hub does not hold is a download failure, and the store is left without a manifest for it.</summary>
    [Fact]
    public async Task AcquireAsync_reports_a_commit_the_hub_does_not_hold_as_a_download_failure()
    {
        //Arrange
        using var folder = new TempDirectory();
        var hub = new InMemoryHubHandler();
        hub.AddRepository(TinySpeechModel.SpeechRepository, "ffffffffffffffffffffffffffffffffffffffff", "apache-2.0");
        hub.AddTextFile(TinySpeechModel.SpeechRepository, "config.json", "{}");
        using var store = new ModelStoreBundleStore(folder.Path, hub);
        var model = new SpeechModelDefinition("tiny", "Tiny", "Test Org", false, new[] { TinySpeechModel.Speech });

        //Act
        Func<Task> act = () => new ModelAcquirer(store).AcquireAsync(model, true, null, TestContext.Current.CancellationToken);

        //Assert
        ModelManagementException thrown = (await act.Should().ThrowAsync<ModelManagementException>()).Which;
        thrown.Failure.Should().Be(ModelManagementFailure.DownloadFailed);
        thrown.InnerException.Should().BeAssignableTo<RegistryException>();
        (await store.InspectAsync(TinySpeechModel.Speech.StoreName, TinySpeechModel.SpeechCommit, TestContext.Current.CancellationToken))
            .State.Should().Be(StoredModelState.Missing);
    }

    /// <summary>A blank store folder is refused when the store is opened.</summary>
    [Fact]
    public void Constructor_refuses_a_blank_folder()
    {
        //Act
        Action act = () => new ModelStoreBundleStore(" ");

        //Assert
        act.Should().Throw<ArgumentException>();
    }
}
