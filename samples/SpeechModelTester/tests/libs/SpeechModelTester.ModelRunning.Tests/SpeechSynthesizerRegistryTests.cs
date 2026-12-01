using System;
using SilverAssertions;
using Xunit;

namespace SpeechModelTester.ModelRunning.Tests;

/// <summary>Which loader loads which model.</summary>
public class SpeechSynthesizerRegistryTests
{
    /// <summary>
    /// The shipped registry has a real loader for each of the three models, over ModelRunner's ISpeechModel:
    /// Maya1's and VoxCPM2's take no language, Qwen3-TTS's takes one of its own.
    /// </summary>
    [Fact]
    public void CreateDefault_has_a_loader_for_each_model()
    {
        //Act
        SpeechSynthesizerRegistry registry = SpeechSynthesizerRegistry.CreateDefault();

        //Assert
        registry.ModelNames.Should().HaveCount(3);
        SpeechModelLoader maya1 = registry.Find(KnownSpeechModels.Maya1).Should().BeOfType<SpeechModelLoader>().Which;
        maya1.ModelName.Should().Be(KnownSpeechModels.Maya1);
        maya1.PassesLanguage.Should().BeFalse();
        maya1.Languages.Should().BeNull();
        SpeechModelLoader qwen = registry.Find(KnownSpeechModels.Qwen3TtsVoiceDesign).Should().BeOfType<SpeechModelLoader>().Which;
        qwen.ModelName.Should().Be(KnownSpeechModels.Qwen3TtsVoiceDesign);
        qwen.PassesLanguage.Should().BeTrue();
        qwen.Languages.Should().BeSameAs(Qwen3TtsSynthesizerFactory.Languages);
        SpeechModelLoader vox = registry.Find(KnownSpeechModels.VoxCpm2).Should().BeOfType<SpeechModelLoader>().Which;
        vox.ModelName.Should().Be(KnownSpeechModels.VoxCpm2);
        vox.PassesLanguage.Should().BeFalse();
        vox.Languages.Should().BeNull();
    }

    /// <summary>Names are compared exactly; an unknown or missing name finds nothing.</summary>
    [Theory]
    [InlineData("Maya1")]
    [InlineData("maya")]
    [InlineData("")]
    [InlineData(null)]
    public void Find_answers_nothing_for_a_name_that_is_not_registered(string name) =>
        SpeechSynthesizerRegistry.CreateDefault().Find(name).Should().BeNull();

    /// <summary>Two loaders for one model would make the choice arbitrary.</summary>
    [Fact]
    public void Constructor_refuses_two_loaders_for_one_model()
    {
        //Act
        Action act = () => new SpeechSynthesizerRegistry(new ISpeechSynthesizerLoader[]
        {
            new PendingSpeechSynthesizerLoader("maya1"),
            new PendingSpeechSynthesizerLoader("maya1")
        });

        //Assert
        act.Should().Throw<ArgumentException>();
    }

    /// <summary>The model names and the roles are the strings the catalogue uses on the other side of the seam.</summary>
    [Fact]
    public void KnownSpeechModels_spell_the_names_and_roles_the_catalogue_uses()
    {
        //Assert
        KnownSpeechModels.Maya1.Should().Be("maya1");
        KnownSpeechModels.Qwen3TtsVoiceDesign.Should().Be("qwen3-tts-voicedesign");
        KnownSpeechModels.VoxCpm2.Should().Be("voxcpm2");
        KnownSpeechModels.SpeechModelRole.Should().Be("speech-model");
        KnownSpeechModels.AudioCodecRole.Should().Be("audio-codec");
        KnownSpeechModels.SpeechModelGgufRole.Should().Be("speech-model-gguf");
        KnownSpeechModels.SpeechModelOnnxRole.Should().Be("speech-model-onnx");
        KnownSpeechModels.AudioCodecOnnxRole.Should().Be("audio-codec-onnx");
    }
}
