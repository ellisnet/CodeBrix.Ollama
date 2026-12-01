using System;
using System.IO;
using System.Threading.Tasks;
using SilverAssertions;
using Xunit;

namespace CodeBrix.Ollama.ModelRunner.Tests;

/// <summary>
/// Loading Qwen3-TTS without a Qwen3-TTS model: the arguments, a projector that is not there (refused before
/// the talker's weights are mapped), and a talker that is not Qwen3-TTS's (refused, and unloaded again) - the
/// last with the repository's tiny conformance model standing in for both files.
/// </summary>
public sealed class Qwen3TtsLoadTests
{
    /// <summary>A path that is not set is refused by name.</summary>
    [Fact]
    public async Task Missing_paths_are_refused()
    {
        //Act
        Func<Task> noModel = () => Qwen3TtsSpeechModel.LoadFromFilesAsync(" ", "p.gguf");
        Func<Task> noProjector = () => Qwen3TtsSpeechModel.LoadFromFilesAsync("m.gguf", null);

        //Assert
        (await noModel.Should().ThrowAsync<ArgumentException>()).Which.ParamName.Should().Be("modelPath");
        (await noProjector.Should().ThrowAsync<ArgumentException>()).Which.ParamName.Should().Be("projectorPath");
    }

    /// <summary>Options out of range are refused before anything is read.</summary>
    [Fact]
    public async Task Bad_options_are_refused()
    {
        //Act
        Func<Task> act = () => Qwen3TtsSpeechModel.LoadFromFilesAsync(
            TestVectors.ConformanceModelPath, TestVectors.ConformanceModelPath, new Qwen3TtsOptions { SubtalkerTopP = 2f });

        //Assert
        await act.Should().ThrowAsync<ArgumentException>();
    }

    /// <summary>A projector that does not exist is refused, naming it, before the talker is loaded.</summary>
    [Fact]
    public async Task A_missing_projector_is_refused()
    {
        //Arrange
        string missing = Path.Combine(Path.GetTempPath(), "codebrix-no-such-mmproj-" + Guid.NewGuid().ToString("N") + ".gguf");

        //Act
        Func<Task> act = () => Qwen3TtsSpeechModel.LoadFromFilesAsync(TestVectors.ConformanceModelPath, missing);

        //Assert
        (await act.Should().ThrowAsync<ModelLoadException>()).Which.Message.Should().Contain(missing);
    }

    /// <summary>A talker of another architecture is refused, naming the architecture, and the load leaves nothing behind.</summary>
    [Fact]
    public async Task A_talker_of_another_architecture_is_refused()
    {
        //Act
        Func<Task> act = () => Qwen3TtsSpeechModel.LoadFromFilesAsync(
            TestVectors.ConformanceModelPath, TestVectors.ConformanceModelPath, new Qwen3TtsOptions { ContextSize = 64, GpuLayers = 0 });

        //Assert
        ModelLoadException error = (await act.Should().ThrowAsync<ModelLoadException>()).Which;
        error.Message.Should().Contain("not a Qwen3-TTS talker");
        error.Message.Should().Contain("'llama'");
    }
}
