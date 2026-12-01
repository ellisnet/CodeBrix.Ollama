using System;
using System.Collections.Generic;
using SilverAssertions;
using Xunit;

namespace SpeechModelTester.ModelRunning.Tests;

/// <summary>The resolved files the runner is handed, and how a synthesizer finds the one it needs.</summary>
public class SpeechModelFilesTests
{
    /// <summary>A part is found by its role.</summary>
    [Fact]
    public void FindComponent_finds_a_part_by_its_role()
    {
        //Arrange
        SpeechModelFiles files = CreateMaya1Files();

        //Act
        SpeechModelComponent gguf = files.FindComponent(KnownSpeechModels.SpeechModelGgufRole);
        SpeechModelComponent missing = files.FindComponent("vocoder");

        //Assert
        gguf.Should().NotBeNull();
        gguf.ModelPath.Should().Be("/store/blobs/sha256-aaaa");
        gguf.Files.Should().BeEmpty();
        missing.Should().BeNull();
    }

    /// <summary>A part a synthesizer needs and was not handed is a failure that says what it was handed.</summary>
    [Fact]
    public void RequireComponent_names_what_was_handed_when_a_part_is_missing()
    {
        //Arrange
        SpeechModelFiles files = CreateMaya1Files();

        //Act
        Action act = () => files.RequireComponent("vocoder");

        //Assert
        SpeechRunningException thrown = act.Should().Throw<SpeechRunningException>().Which;
        thrown.Failure.Should().Be(SpeechRunningFailure.MissingFiles);
        thrown.Message.Should().Contain("vocoder");
        thrown.Message.Should().Contain(KnownSpeechModels.AudioCodecOnnxRole);
    }

    /// <summary>A bundle's file is found by the publisher's own relative path.</summary>
    [Fact]
    public void RequireFile_finds_a_file_by_the_publishers_path()
    {
        //Arrange
        SpeechModelComponent codec = CreateMaya1Files().RequireComponent(KnownSpeechModels.AudioCodecOnnxRole);

        //Act
        string path = codec.RequireFile("decoder.onnx");
        Action missing = () => codec.RequireFile("encoder.onnx");

        //Assert
        path.Should().Be("/store/blobs/sha256-bbbb");
        missing.Should().Throw<SpeechRunningException>()
            .Which.Failure.Should().Be(SpeechRunningFailure.MissingFiles);
    }

    /// <summary>Two parts cannot play one role: a synthesizer would not know which to load.</summary>
    [Fact]
    public void Constructor_refuses_two_parts_with_one_role()
    {
        //Arrange
        var components = new[]
        {
            new SpeechModelComponent("speech-model", "a", "pytorch", null, null),
            new SpeechModelComponent("speech-model", "b", "pytorch", null, null)
        };

        //Act
        Action act = () => new SpeechModelFiles("maya1", components);

        //Assert
        act.Should().Throw<ArgumentException>();
    }

    /// <summary>A part cannot list one file twice.</summary>
    [Fact]
    public void Component_refuses_a_file_listed_twice()
    {
        //Arrange
        var files = new[]
        {
            new KeyValuePair<string, string>("config.json", "/a"),
            new KeyValuePair<string, string>("config.json", "/b")
        };

        //Act
        Action act = () => new SpeechModelComponent("speech-model", "x", null, null, files);

        //Assert
        act.Should().Throw<ArgumentException>();
    }

    /// <summary>
    /// A GGUF part carries its projector files in order (Qwen3-TTS's one), a copy of what it was handed with the
    /// blank entries left out; a part handed none has an empty list, never a null one.
    /// </summary>
    [Fact]
    public void Component_carries_its_projector_files()
    {
        //Arrange
        var handed = new List<string> { "/store/blobs/sha256-projector", " ", null, "/store/blobs/sha256-second" };

        //Act
        var withProjector = new SpeechModelComponent(
            KnownSpeechModels.SpeechModelGgufRole, "x-gguf", "gguf", "/store/blobs/sha256-talker", null, handed);
        handed.Clear();
        var without = new SpeechModelComponent(KnownSpeechModels.SpeechModelGgufRole, "y-gguf", "gguf", "/t", null);

        //Assert
        withProjector.ProjectorPaths.Should().Equal("/store/blobs/sha256-projector", "/store/blobs/sha256-second");
        without.ProjectorPaths.Should().NotBeNull();
        without.ProjectorPaths.Should().BeEmpty();
    }

    /// <summary>The files Maya1's runner would be handed: the GGUF conversion and the SNAC decoder's graph.</summary>
    /// <returns>The files.</returns>
    private static SpeechModelFiles CreateMaya1Files()
    {
        return new SpeechModelFiles(KnownSpeechModels.Maya1, new[]
        {
            new SpeechModelComponent(
                KnownSpeechModels.SpeechModelGgufRole,
                "hf.co/maya-research/maya1:b1b9b38ca9decbfcfd6c98ea93dd502bfd0f9572-gguf",
                "gguf",
                "/store/blobs/sha256-aaaa",
                null),
            new SpeechModelComponent(
                KnownSpeechModels.AudioCodecOnnxRole,
                "hf.co/hubertsiuzdak/snac_24khz:d73ad176a12188fcf4f360ba3bf2c2fbbe8f58ec-onnx",
                "onnx",
                null,
                new[] { new KeyValuePair<string, string>("decoder.onnx", "/store/blobs/sha256-bbbb") })
        });
    }
}
