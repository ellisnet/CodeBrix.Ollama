using System;
using System.Threading.Tasks;
using SilverAssertions;
using Xunit;

namespace SpeechModelTester.ModelRunning.Tests;

/// <summary>
/// The stand-in for a model whose runner is not written yet: it refuses with a failure the application turns
/// into "not implemented yet", and touches nothing.
/// </summary>
public class PendingRunnerTests
{
    /// <summary>A pending loader refuses to load, naming its model.</summary>
    [Fact]
    public async Task PendingSpeechSynthesizerLoader_refuses_to_load()
    {
        //Arrange
        var loader = new PendingSpeechSynthesizerLoader(KnownSpeechModels.Maya1);
        var files = new SpeechModelFiles(KnownSpeechModels.Maya1, Array.Empty<SpeechModelComponent>());

        //Act
        Func<Task> act = () => loader.LoadAsync(files, TestContext.Current.CancellationToken);

        //Assert
        SpeechRunningException thrown = (await act.Should().ThrowAsync<SpeechRunningException>()).Which;
        thrown.Failure.Should().Be(SpeechRunningFailure.NotImplemented);
        thrown.Message.Should().Be("speech generation for maya1 is not implemented yet");
        loader.ModelName.Should().Be(KnownSpeechModels.Maya1);
    }

    /// <summary>A pending loader with a reason says it after "not implemented yet".</summary>
    [Fact]
    public async Task PendingSpeechSynthesizerLoader_gives_its_reason()
    {
        //Arrange
        var loader = new PendingSpeechSynthesizerLoader(
            KnownSpeechModels.VoxCpm2,
            "its one-time setup (the int8 ONNX export) is in place, but CodeBrix.Ollama.ModelRunner has no VoxCPM2 "
                + "speech model to run it with yet");
        var files = new SpeechModelFiles(KnownSpeechModels.VoxCpm2, Array.Empty<SpeechModelComponent>());

        //Act
        Func<Task> act = () => loader.LoadAsync(files, TestContext.Current.CancellationToken);

        //Assert
        SpeechRunningException thrown = (await act.Should().ThrowAsync<SpeechRunningException>()).Which;
        thrown.Failure.Should().Be(SpeechRunningFailure.NotImplemented);
        thrown.Message.Should().Be("speech generation for voxcpm2 is not implemented yet: its one-time setup (the int8 "
            + "ONNX export) is in place, but CodeBrix.Ollama.ModelRunner has no VoxCPM2 speech model to run it with yet");
        new PendingSpeechSynthesizerLoader("maya1", "  ").Reason.Should().BeNull();
    }

    /// <summary>A pending loader needs a model name.</summary>
    [Fact]
    public void PendingSpeechSynthesizerLoader_needs_a_model_name()
    {
        //Act
        Action act = () => new PendingSpeechSynthesizerLoader(" ");

        //Assert
        act.Should().Throw<ArgumentException>();
    }
}
