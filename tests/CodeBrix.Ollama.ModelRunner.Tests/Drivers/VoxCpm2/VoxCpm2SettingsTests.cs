using System;
using SilverAssertions;
using Xunit;

namespace CodeBrix.Ollama.ModelRunner.Tests;

/// <summary>
/// VoxCPM2's per-request settings: the publisher's limits by default, a request's overrides, the sampling
/// settings refused by name, and the limits a prompt's length makes - <c>int(6L + 10)</c>, the cache's room, and the
/// bad-case threshold.
/// </summary>
public sealed class VoxCpm2SettingsTests
{
    /// <summary>With no overrides, max_len 4096 and four patches before a stop is obeyed (min_len 2).</summary>
    [Fact]
    public void Resolve_with_no_overrides_is_the_publishers()
    {
        //Arrange and act
        VoxCpm2Settings settings = VoxCpm2Settings.Resolve(null, VoxCpm2Fixtures.Bundle());

        //Assert
        settings.MaxNewTokens.Should().Be(VoxCpm2SpeechModel.DefaultMaxNewTokens);
        settings.MinNewTokens.Should().Be(VoxCpm2SpeechModel.DefaultMinNewTokens);
    }

    /// <summary>The sampling settings have no meaning for VoxCPM2 and are refused by name.</summary>
    [Theory]
    [InlineData(nameof(SpeechGenerationOptions.Temperature))]
    [InlineData(nameof(SpeechGenerationOptions.TopP))]
    [InlineData(nameof(SpeechGenerationOptions.TopK))]
    [InlineData(nameof(SpeechGenerationOptions.RepetitionPenalty))]
    public void Resolve_refuses_the_sampling_settings_by_name(string name)
    {
        //Arrange
        SpeechGenerationOptions options = new SpeechGenerationOptions();
        switch (name)
        {
            case nameof(SpeechGenerationOptions.Temperature): options.Temperature = 0.7f; break;
            case nameof(SpeechGenerationOptions.TopP): options.TopP = 0.9f; break;
            case nameof(SpeechGenerationOptions.TopK): options.TopK = 50; break;
            default: options.RepetitionPenalty = 1.1f; break;
        }

        //Act
        Action act = () => VoxCpm2Settings.Resolve(options, VoxCpm2Fixtures.Bundle());

        //Assert
        act.Should().Throw<NotSupportedException>().WithMessage("*" + name + "*");
    }

    /// <summary>A limit outside its range is refused.</summary>
    [Theory]
    [InlineData(0, null)]
    [InlineData(10, 11)]
    [InlineData(10, -1)]
    public void Resolve_refuses_limits_outside_their_range(int maximum, int? minimum)
    {
        //Arrange
        SpeechGenerationOptions options = new SpeechGenerationOptions { MaxNewTokens = maximum, MinNewTokens = minimum };

        //Act
        Action act = () => VoxCpm2Settings.Resolve(options, VoxCpm2Fixtures.Bundle());

        //Assert
        act.Should().Throw<ArgumentOutOfRangeException>();
    }

    /// <summary>The default minimum gives way to a smaller maximum the caller asked for.</summary>
    [Fact]
    public void The_default_minimum_gives_way_to_a_smaller_maximum()
    {
        //Arrange and act
        VoxCpm2Settings settings = VoxCpm2Settings.Resolve(
            new SpeechGenerationOptions { MaxNewTokens = 2 }, VoxCpm2Fixtures.Bundle());

        //Assert
        settings.MaxNewTokens.Should().Be(2);
        settings.MinNewTokens.Should().Be(2);
    }

    /// <summary>For the contract's example (L = 19, N = 20): int(19 * 6 + 10) = 124 patches, and a bad case from 114.</summary>
    [Fact]
    public void LimitsFor_takes_the_publishers_cap_from_the_text_length()
    {
        //Arrange
        VoxCpm2Bundle bundle = VoxCpm2Fixtures.Bundle();

        //Act
        VoxCpm2Limits limits = VoxCpm2Settings.Resolve(null, bundle).LimitsFor(19, 20, bundle);

        //Assert
        limits.MaxPatches.Should().Be(124);
        limits.MinPatches.Should().Be(4);
        limits.AtLimit.Should().Be(FinishReason.Length);
        limits.BadCasePatches.Should().Be(114.0);
    }

    /// <summary>A smaller MaxNewTokens wins over the text's cap.</summary>
    [Fact]
    public void LimitsFor_honours_a_smaller_maximum()
    {
        //Arrange
        VoxCpm2Bundle bundle = VoxCpm2Fixtures.Bundle();

        //Act
        VoxCpm2Limits limits = VoxCpm2Settings.Resolve(new SpeechGenerationOptions { MaxNewTokens = 30 }, bundle)
            .LimitsFor(19, 20, bundle);

        //Assert
        limits.MaxPatches.Should().Be(30);
        limits.AtLimit.Should().Be(FinishReason.Length);
    }

    /// <summary>A prompt that leaves the cache less room than the limit lowers it to fit and reports a full context.</summary>
    [Fact]
    public void LimitsFor_lowers_the_limit_to_the_caches_room()
    {
        //Arrange
        VoxCpm2Bundle bundle = VoxCpm2Fixtures.Bundle();

        //Act
        VoxCpm2Limits limits = VoxCpm2Settings.Resolve(null, bundle).LimitsFor(8141, 8142, bundle);

        //Assert
        limits.MaxPatches.Should().Be(50);
        limits.AtLimit.Should().Be(FinishReason.ContextFull);
    }

    /// <summary>A prompt that fills the cache is refused: there is no room for a single patch.</summary>
    [Fact]
    public void LimitsFor_refuses_a_prompt_that_fills_the_cache()
    {
        //Arrange
        VoxCpm2Bundle bundle = VoxCpm2Fixtures.Bundle();

        //Act
        Action act = () => VoxCpm2Settings.Resolve(null, bundle).LimitsFor(8191, 8192, bundle);

        //Assert
        act.Should().Throw<ArgumentException>().WithMessage("*8192*");
    }
}
