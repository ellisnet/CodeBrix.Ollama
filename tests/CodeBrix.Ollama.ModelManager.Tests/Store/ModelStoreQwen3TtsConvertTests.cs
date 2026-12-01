using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using SilverAssertions;
using Xunit;

namespace CodeBrix.Ollama.ModelManager.Tests;

/// <summary>
/// Covers converting a stored Qwen3-TTS checkpoint: the two files it writes are stored as ONE model - the
/// backbone as its model layer, the projector as a projector layer - which resolves to a model path and a
/// projector path, records its provenance, and carries no stop parameter.
/// </summary>
public sealed class ModelStoreQwen3TtsConvertTests
{
    private const string SourceName = "local/fixtures/qwen3-tts-voicedesign:latest";

    [Fact]
    public async Task ConvertToGgufAsync_stores_the_backbone_and_the_projector_as_one_model()
    {
        //Arrange
        using var directory = new TempStoreDirectory();
        using var checkpoint = new Qwen3TtsTestCheckpoint(false);
        using var store = new ModelStore(new ModelStoreOptions
        {
            StoreDirectory = directory.DirectoryPath,
            DefaultRegistryHost = "registry.test"
        });
        await store.ImportBundleAsync(SourceName, checkpoint.DirectoryPath,
            new ImportOptions { License = new LicenseRecord("apache-2.0", "https://example.test/qwen", null) },
            TestContext.Current.CancellationToken);
        var statuses = new List<string>();
        var progress = new SynchronousProgress(report => statuses.Add(report.Status));

        //Act
        ConvertResult result = await store.ConvertToGgufAsync(SourceName, null, progress,
            TestContext.Current.CancellationToken);

        //Assert
        result.Name.Should().Be("local/fixtures/qwen3-tts-voicedesign:gguf");
        result.Architecture.Should().Be(CheckpointArchitecture.Qwen3Tts);
        result.TypeWritten.Should().Be(GgufOutputType.BF16);
        result.TensorCount.Should().Be(14);
        result.ProjectorTensorCount.Should().BeGreaterThan(0);
        statuses.Should().BeEquivalentTo(new[]
        {
            "materializing source", "reading checkpoint", "writing gguf", "writing projector gguf",
            "creating model", "success"
        }, options => options.WithStrictOrdering());

        ResolvedModel resolved = await store.ResolveAsync(result.Name, TestContext.Current.CancellationToken);
        File.Exists(resolved.ModelPath).Should().BeTrue();
        resolved.ProjectorPaths.Should().HaveCount(1);
        File.Exists(resolved.ProjectorPaths[0]).Should().BeTrue();
        new FileInfo(resolved.ModelPath).Length.Should().Be(result.OutputBytes);
        new FileInfo(resolved.ProjectorPaths[0]).Length.Should().Be(result.ProjectorBytes);
        resolved.Parameters.Should().BeNull("a Qwen3-TTS model stops on the end of speech its GGUF file names");

        ModelInfo info = await store.ShowAsync(result.Name, TestContext.Current.CancellationToken);
        info.Metadata.Architecture.Should().Be("qwen3tts");
        info.ProjectorMetadata.Should().HaveCount(1);
        info.ProjectorMetadata[0].Architecture.Should().Be("clip");
        info.ProjectorMetadata[0].Kind.Should().Be("mmproj");
        info.Config.ModelFamily.Should().Be("qwen3tts");
        info.DerivedFrom.Should().Be(SourceName);
        info.Settings["architecture"].Should().Be("Qwen3Tts");
        info.Settings["outputType"].Should().Be("BF16");
        info.Manifest.Layers.Select(layer => layer.MediaType).Should().Contain(new[]
        {
            MediaTypes.Model, MediaTypes.Projector
        });
    }

    [Fact]
    public async Task ConvertToGgufAsync_refuses_qwen3_tts_for_a_checkpoint_that_is_not_one()
    {
        //Arrange
        using var directory = new TempStoreDirectory();
        using var store = new ModelStore(new ModelStoreOptions
        {
            StoreDirectory = directory.DirectoryPath,
            DefaultRegistryHost = "registry.test"
        });
        const string llama = "local/fixtures/tinyllama-123k:latest";
        await store.ImportBundleAsync(llama, ConvertFixtureFiles.CheckpointPath("tinyllama-123k"), null,
            TestContext.Current.CancellationToken);

        //Act
        System.Func<Task> act = () => store.ConvertToGgufAsync(llama,
            new ConvertOptions { Architecture = CheckpointArchitecture.Qwen3Tts }, null,
            TestContext.Current.CancellationToken);

        //Assert
        (await act.Should().ThrowAsync<System.NotSupportedException>()).Which.Message.Should().Contain("Qwen3-TTS");
    }

    private sealed class SynchronousProgress : System.IProgress<PullProgress>
    {
        private readonly System.Action<PullProgress> _report;

        internal SynchronousProgress(System.Action<PullProgress> report)
        {
            _report = report;
        }

        public void Report(PullProgress value) => _report(value);
    }
}
