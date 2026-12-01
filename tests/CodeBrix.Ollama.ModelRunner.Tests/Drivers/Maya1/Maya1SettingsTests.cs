using System;
using SilverAssertions;
using Xunit;

namespace CodeBrix.Ollama.ModelRunner.Tests;

/// <summary>
/// Maya1's generation settings: the card's values, how they become a token-level request - the sampler order,
/// the whole-context penalty over the prompt, the one stop token held back for the minimum - and how a
/// request's overrides are applied and checked.
/// </summary>
public sealed class Maya1SettingsTests
{
    /// <summary>With no overrides, the settings are the card's.</summary>
    [Fact]
    public void Resolve_with_no_overrides_is_the_cards_call()
    {
        //Arrange and act
        Maya1Settings settings = Maya1Settings.Resolve(null);

        //Assert
        settings.Temperature.Should().Be(0.4f);
        settings.TopP.Should().Be(0.9f);
        settings.TopK.Should().Be(50);
        settings.RepetitionPenalty.Should().Be(1.1f);
        settings.MaxNewTokens.Should().Be(2048);
        settings.MinNewTokens.Should().Be(28);
    }

    /// <summary>The request the settings make is the card's transformers call, mapped onto the engine.</summary>
    [Fact]
    public void ToRequest_maps_the_cards_call_onto_the_engine()
    {
        //Arrange
        int[] prompt = { 128259, 128000, 1, 128009, 128260, 128261, 128257 };

        //Act
        TokenGenerationRequest request = Maya1Settings.Resolve(null).ToRequest(prompt, 1234u);

        //Assert
        request.PromptTokens.Should().Equal(prompt);
        request.MaxNewTokens.Should().Be(2048);
        request.MinNewTokens.Should().Be(28);
        request.StopTokens.Should().Equal(128258);
        request.StopOnEndOfGeneration.Should().BeFalse();
        request.Order.Should().Be(TokenSamplerOrder.Transformers);
        request.PenalizePrompt.Should().BeTrue();
        request.ReusePromptCache.Should().BeFalse();

        SamplingOptions sampling = request.Sampling;
        sampling.Temperature.Should().Be(0.4f);
        sampling.TopK.Should().Be(50);
        sampling.TopP.Should().Be(0.9f);
        sampling.MinP.Should().Be(0f);
        sampling.TypicalP.Should().Be(1f);
        sampling.RepeatPenalty.Should().Be(1.1f);
        sampling.RepeatLastN.Should().Be(-1);
        sampling.PresencePenalty.Should().Be(0f);
        sampling.FrequencyPenalty.Should().Be(0f);
        sampling.Seed.Should().Be(1234u);
    }

    /// <summary>Every override replaces its default.</summary>
    [Fact]
    public void Resolve_applies_every_override()
    {
        //Arrange
        SpeechGenerationOptions overrides = new SpeechGenerationOptions
        {
            Temperature = 0.7f,
            TopP = 0.95f,
            TopK = 0,
            RepetitionPenalty = 1.0f,
            MaxNewTokens = 700,
            MinNewTokens = 7,
        };

        //Act
        Maya1Settings settings = Maya1Settings.Resolve(overrides);

        //Assert
        settings.Temperature.Should().Be(0.7f);
        settings.TopP.Should().Be(0.95f);
        settings.TopK.Should().Be(0);
        settings.RepetitionPenalty.Should().Be(1.0f);
        settings.MaxNewTokens.Should().Be(700);
        settings.MinNewTokens.Should().Be(7);
    }

    /// <summary>A maximum below the card's minimum pulls the default minimum down with it.</summary>
    [Fact]
    public void Resolve_lowers_the_default_minimum_to_a_smaller_maximum()
    {
        //Arrange and act
        Maya1Settings settings = Maya1Settings.Resolve(new SpeechGenerationOptions { MaxNewTokens = 14 });

        //Assert
        settings.MaxNewTokens.Should().Be(14);
        settings.MinNewTokens.Should().Be(14);
    }

    /// <summary>A minimum the caller asked for above the maximum is refused, not lowered.</summary>
    [Fact]
    public void Resolve_refuses_an_explicit_minimum_above_the_maximum()
    {
        //Arrange
        Action act = () => Maya1Settings.Resolve(new SpeechGenerationOptions { MaxNewTokens = 14, MinNewTokens = 15 });

        //Act and assert
        act.Should().Throw<ArgumentOutOfRangeException>().Which.ParamName.Should().Be("MinNewTokens");
    }

    /// <summary>Each value outside its range is refused, naming the property.</summary>
    [Theory]
    [InlineData("Temperature")]
    [InlineData("TopP")]
    [InlineData("TopK")]
    [InlineData("RepetitionPenalty")]
    [InlineData("MaxNewTokens")]
    public void Resolve_refuses_a_value_outside_its_range(string property)
    {
        //Arrange
        SpeechGenerationOptions overrides = property switch
        {
            "Temperature" => new SpeechGenerationOptions { Temperature = float.NaN },
            "TopP" => new SpeechGenerationOptions { TopP = 0f },
            "TopK" => new SpeechGenerationOptions { TopK = -1 },
            "RepetitionPenalty" => new SpeechGenerationOptions { RepetitionPenalty = 0f },
            _ => new SpeechGenerationOptions { MaxNewTokens = 0 },
        };
        Action act = () => Maya1Settings.Resolve(overrides);

        //Act and assert
        act.Should().Throw<ArgumentOutOfRangeException>().Which.ParamName.Should().Be(property);
    }

    /// <summary>A temperature of nought is allowed; it means the most likely token every time.</summary>
    [Fact]
    public void Resolve_accepts_a_temperature_of_nought()
    {
        //Arrange and act
        Maya1Settings settings = Maya1Settings.Resolve(new SpeechGenerationOptions { Temperature = 0f });

        //Assert
        settings.Temperature.Should().Be(0f);
    }
}
