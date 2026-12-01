using System;
using SilverAssertions;
using Xunit;

namespace CodeBrix.Ollama.ModelRunner.Tests;

/// <summary>
/// Qwen3-TTS's settings: the talker's defaults (<c>generation_config.json</c> plus the reference's
/// <c>min_new_tokens=2</c>), how <see cref="SpeechGenerationOptions"/> maps onto them, and the load options'
/// code-predictor settings and their checks.
/// </summary>
public sealed class Qwen3TtsSettingsTests
{
    /// <summary>With no overrides, the talker samples as the checkpoint's generation config says.</summary>
    [Fact]
    public void Resolve_with_no_overrides_is_the_generation_config()
    {
        //Act
        Qwen3TtsSettings settings = Qwen3TtsSettings.Resolve(null);

        //Assert
        settings.Temperature.Should().Be(0.9f);
        settings.TopP.Should().Be(1.0f);
        settings.TopK.Should().Be(50);
        settings.RepetitionPenalty.Should().Be(1.05f);
        settings.MaxNewTokens.Should().Be(2048);
        settings.MinNewTokens.Should().Be(2);
    }

    /// <summary>Every override replaces its default: they are the talker's, a token being one frame.</summary>
    [Fact]
    public void Resolve_applies_every_override()
    {
        //Arrange
        SpeechGenerationOptions overrides = new SpeechGenerationOptions
        {
            Temperature = 0.6f,
            TopP = 0.8f,
            TopK = 0,
            RepetitionPenalty = 1.0f,
            MaxNewTokens = 125,
            MinNewTokens = 10,
        };

        //Act
        Qwen3TtsSettings settings = Qwen3TtsSettings.Resolve(overrides);

        //Assert
        settings.Temperature.Should().Be(0.6f);
        settings.TopP.Should().Be(0.8f);
        settings.TopK.Should().Be(0);
        settings.RepetitionPenalty.Should().Be(1.0f);
        settings.MaxNewTokens.Should().Be(125);
        settings.MinNewTokens.Should().Be(10);
    }

    /// <summary>The default minimum gives way to a smaller maximum; an explicit one above the maximum is refused.</summary>
    [Fact]
    public void The_minimum_gives_way_to_a_smaller_maximum()
    {
        //Act
        Qwen3TtsSettings settings = Qwen3TtsSettings.Resolve(new SpeechGenerationOptions { MaxNewTokens = 1 });
        Action act = () => Qwen3TtsSettings.Resolve(new SpeechGenerationOptions { MaxNewTokens = 1, MinNewTokens = 2 });

        //Assert
        settings.MinNewTokens.Should().Be(1);
        act.Should().Throw<ArgumentOutOfRangeException>().Which.ParamName.Should().Be(nameof(SpeechGenerationOptions.MinNewTokens));
    }

    /// <summary>Every value outside its range is refused by name.</summary>
    [Theory]
    [InlineData(nameof(SpeechGenerationOptions.Temperature))]
    [InlineData(nameof(SpeechGenerationOptions.TopP))]
    [InlineData(nameof(SpeechGenerationOptions.TopK))]
    [InlineData(nameof(SpeechGenerationOptions.RepetitionPenalty))]
    [InlineData(nameof(SpeechGenerationOptions.MaxNewTokens))]
    [InlineData(nameof(SpeechGenerationOptions.MinNewTokens))]
    public void Out_of_range_values_are_refused(string name)
    {
        //Arrange
        SpeechGenerationOptions options = name switch
        {
            nameof(SpeechGenerationOptions.Temperature) => new SpeechGenerationOptions { Temperature = float.NaN },
            nameof(SpeechGenerationOptions.TopP) => new SpeechGenerationOptions { TopP = 0f },
            nameof(SpeechGenerationOptions.TopK) => new SpeechGenerationOptions { TopK = -1 },
            nameof(SpeechGenerationOptions.RepetitionPenalty) => new SpeechGenerationOptions { RepetitionPenalty = 0f },
            nameof(SpeechGenerationOptions.MaxNewTokens) => new SpeechGenerationOptions { MaxNewTokens = 0 },
            _ => new SpeechGenerationOptions { MinNewTokens = -1 },
        };

        //Act
        Action act = () => Qwen3TtsSettings.Resolve(options);

        //Assert
        act.Should().Throw<ArgumentOutOfRangeException>().Which.ParamName.Should().Be(name);
    }

    /// <summary>The load options default to the reference's code-predictor settings and the documented context.</summary>
    [Fact]
    public void The_load_options_default_to_the_reference()
    {
        //Act
        Qwen3TtsOptions options = Qwen3TtsSpeechModel.Copy(null);

        //Assert
        options.ContextSize.Should().Be(4096u);
        options.SubtalkerTemperature.Should().Be(0.9f);
        options.SubtalkerTopK.Should().Be(50);
        options.SubtalkerTopP.Should().Be(1.0f);
        options.DefaultVoiceDescription.Should().BeNull();
        options.LoadMode.Should().Be(ModelLoadMode.MemoryMap);
        options.GpuLayers.Should().BeNull();
    }

    /// <summary>The options are copied, so a later change to the caller's object changes nothing.</summary>
    [Fact]
    public void The_load_options_are_copied()
    {
        //Arrange
        Qwen3TtsOptions mine = new Qwen3TtsOptions { SubtalkerTopK = 20, DefaultVoiceDescription = "A deep voice.", Threads = 3 };

        //Act
        Qwen3TtsOptions copy = Qwen3TtsSpeechModel.Copy(mine);
        mine.SubtalkerTopK = 7;

        //Assert
        copy.Should().NotBeSameAs(mine);
        copy.SubtalkerTopK.Should().Be(20);
        copy.DefaultVoiceDescription.Should().Be("A deep voice.");
        copy.Threads.Should().Be(3);
    }

    /// <summary>Code-predictor settings outside their range, and a zero context, are refused.</summary>
    [Theory]
    [InlineData(0f, 50, 1f, 4096u)]
    [InlineData(float.PositiveInfinity, 50, 1f, 4096u)]
    [InlineData(0.9f, -1, 1f, 4096u)]
    [InlineData(0.9f, 50, 0f, 4096u)]
    [InlineData(0.9f, 50, 1.5f, 4096u)]
    [InlineData(0.9f, 50, 1f, 0u)]
    public void Bad_load_options_are_refused(float temperature, int topK, float topP, uint context)
    {
        //Arrange
        Qwen3TtsOptions options = new Qwen3TtsOptions
        {
            SubtalkerTemperature = temperature,
            SubtalkerTopK = topK,
            SubtalkerTopP = topP,
            ContextSize = context,
        };

        //Act
        Action act = () => Qwen3TtsSpeechModel.Copy(options);

        //Assert
        act.Should().Throw<ArgumentException>();
    }
}
