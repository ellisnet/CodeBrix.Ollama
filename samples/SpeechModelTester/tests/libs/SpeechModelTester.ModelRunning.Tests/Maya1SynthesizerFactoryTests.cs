using System;
using System.Collections.Generic;
using System.IO;
using System.Threading.Tasks;
using SilverAssertions;
using Xunit;

namespace SpeechModelTester.ModelRunning.Tests;

/// <summary>
/// Which of Maya1's prepared files go where: the GGUF by its weights file, the SNAC bundle by its publisher's
/// names. A part that is missing is said before anything is opened, and a load of files that are not there
/// is a load failure naming Maya1. No model is loaded.
/// </summary>
public class Maya1SynthesizerFactoryTests
{
    /// <summary>A Maya1 handed no GGUF speech model says which part it was not handed.</summary>
    [Fact]
    public async Task LoadAsync_needs_the_gguf_speech_model()
    {
        //Arrange
        var files = new SpeechModelFiles(KnownSpeechModels.Maya1, new[] { Snac("/nowhere") });

        //Act
        Func<Task> act = () => Maya1SynthesizerFactory.LoadAsync(files, TestContext.Current.CancellationToken);

        //Assert
        SpeechRunningException thrown = (await act.Should().ThrowAsync<SpeechRunningException>()).Which;
        thrown.Failure.Should().Be(SpeechRunningFailure.MissingFiles);
        thrown.Message.Should().Contain("maya1 was handed no speech-model-gguf");
    }

    /// <summary>A "GGUF" part with no weights file is not a GGUF model.</summary>
    [Fact]
    public async Task LoadAsync_needs_the_ggufs_weights_file()
    {
        //Arrange
        var files = new SpeechModelFiles(KnownSpeechModels.Maya1, new[]
        {
            new SpeechModelComponent(KnownSpeechModels.SpeechModelGgufRole, "hf.co/maya-research/maya1:x-gguf", "gguf", null, null),
            Snac("/nowhere")
        });

        //Act
        Func<Task> act = () => Maya1SynthesizerFactory.LoadAsync(files, TestContext.Current.CancellationToken);

        //Assert
        (await act.Should().ThrowAsync<SpeechRunningException>())
            .Which.Message.Should().Be("hf.co/maya-research/maya1:x-gguf is not a GGUF model: the store gave no weights file for it.");
    }

    /// <summary>The SNAC bundle must hold the descriptor the decoder is found through.</summary>
    [Fact]
    public async Task LoadAsync_needs_the_snac_descriptor()
    {
        //Arrange
        var files = new SpeechModelFiles(KnownSpeechModels.Maya1, new[]
        {
            Gguf("/nowhere/maya1.gguf"),
            new SpeechModelComponent(
                KnownSpeechModels.AudioCodecOnnxRole,
                "hf.co/hubertsiuzdak/snac_24khz:x-onnx",
                "onnx",
                null,
                new[] { new KeyValuePair<string, string>("snac_decoder.onnx", "/nowhere/graph") })
        });

        //Act
        Func<Task> act = () => Maya1SynthesizerFactory.LoadAsync(files, TestContext.Current.CancellationToken);

        //Assert
        SpeechRunningException thrown = (await act.Should().ThrowAsync<SpeechRunningException>()).Which;
        thrown.Failure.Should().Be(SpeechRunningFailure.MissingFiles);
        thrown.Message.Should().Contain("has no file called snac_decoder.json");
    }

    /// <summary>
    /// Files that are not on disk reach ModelRunner, which refuses them, and the loader reports a load failure
    /// naming Maya1. (ModelRunner opens the small codec first, so no native engine is started.)
    /// </summary>
    [Fact]
    public async Task Loader_reports_files_that_are_not_there_as_a_load_failure()
    {
        //Arrange
        string nowhere = Path.Combine(Path.GetTempPath(), "SpeechModelTester-missing-" + Guid.NewGuid().ToString("N"));
        var files = new SpeechModelFiles(KnownSpeechModels.Maya1, new[]
        {
            Gguf(Path.Combine(nowhere, "maya1.gguf")),
            Snac(nowhere)
        });

        //Act
        Func<Task> act = () => Maya1SynthesizerFactory.CreateLoader().LoadAsync(files, TestContext.Current.CancellationToken);

        //Assert
        SpeechRunningException thrown = (await act.Should().ThrowAsync<SpeechRunningException>()).Which;
        thrown.Failure.Should().Be(SpeechRunningFailure.LoadFailed);
        thrown.Message.Should().StartWith("maya1 could not be loaded: ");
        Directory.Exists(nowhere).Should().BeFalse();
    }

    private static SpeechModelComponent Gguf(string path)
    {
        return new SpeechModelComponent(
            KnownSpeechModels.SpeechModelGgufRole, "hf.co/maya-research/maya1:x-gguf", "gguf", path, null);
    }

    private static SpeechModelComponent Snac(string folder)
    {
        return new SpeechModelComponent(
            KnownSpeechModels.AudioCodecOnnxRole,
            "hf.co/hubertsiuzdak/snac_24khz:x-onnx",
            "onnx",
            null,
            new[]
            {
                new KeyValuePair<string, string>("snac_decoder.json", Path.Combine(folder, "sha256-json")),
                new KeyValuePair<string, string>("snac_decoder.onnx", Path.Combine(folder, "sha256-onnx"))
            });
    }
}
