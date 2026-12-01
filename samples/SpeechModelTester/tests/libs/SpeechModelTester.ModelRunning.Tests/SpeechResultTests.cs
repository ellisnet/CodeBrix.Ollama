using System;
using SilverAssertions;
using Xunit;

namespace SpeechModelTester.ModelRunning.Tests;

/// <summary>The audio a generation produced, and the arithmetic the summary relies on.</summary>
public class SpeechResultTests
{
    /// <summary>A second of mono audio at 24 kHz is 24,000 samples, one frame each.</summary>
    [Fact]
    public void Duration_of_mono_audio_is_the_sample_count_over_the_rate()
    {
        //Act
        var result = new SpeechResult(new float[24_000], 24_000, 1, null);

        //Assert
        result.FrameCount.Should().Be(24_000L);
        result.Duration.Should().Be(TimeSpan.FromSeconds(1));
    }

    /// <summary>Interleaved stereo has two samples per frame, so the same samples last half as long.</summary>
    [Fact]
    public void Duration_of_stereo_audio_counts_frames_not_samples()
    {
        //Act
        var result = new SpeechResult(new float[48_000], 48_000, 2, null);

        //Assert
        result.FrameCount.Should().Be(24_000L);
        result.Duration.Should().Be(TimeSpan.FromSeconds(0.5));
    }

    /// <summary>The samples are kept, not copied, because a minute of audio is millions of them.</summary>
    [Fact]
    public void Constructor_keeps_the_sample_array()
    {
        //Arrange
        var samples = new[] { 0.25f, -0.5f };

        //Act
        var result = new SpeechResult(samples, 16_000, 1, null);

        //Assert
        result.Samples.Should().BeSameAs(samples);
    }

    /// <summary>No statistics read as statistics that say nothing.</summary>
    [Fact]
    public void Constructor_reads_missing_stats_as_none()
    {
        //Act
        var result = new SpeechResult(new float[2], 16_000, 1, null);

        //Assert
        result.Stats.Should().BeSameAs(SpeechGenerationStats.None);
        result.Stats.GeneratedTokens.Should().Be(0);
        result.Stats.FinishReason.Should().BeNull();
    }

    /// <summary>A rate and a channel count must be positive.</summary>
    [Theory]
    [InlineData(0, 1)]
    [InlineData(-1, 1)]
    [InlineData(24_000, 0)]
    [InlineData(24_000, -2)]
    public void Constructor_refuses_a_rate_or_channel_count_that_is_not_positive(int sampleRate, int channels)
    {
        //Act
        Action act = () => new SpeechResult(new float[4], sampleRate, channels, null);

        //Assert
        act.Should().Throw<ArgumentOutOfRangeException>();
    }

    /// <summary>Three samples cannot be stereo.</summary>
    [Fact]
    public void Constructor_refuses_samples_that_are_not_whole_frames()
    {
        //Act
        Action act = () => new SpeechResult(new float[3], 24_000, 2, null);

        //Assert
        act.Should().Throw<ArgumentException>();
    }

    /// <summary>Statistics with a negative count are refused.</summary>
    [Fact]
    public void Stats_refuse_negative_counts()
    {
        //Act
        Action act = () => new SpeechGenerationStats(-1, 0, null);

        //Assert
        act.Should().Throw<ArgumentOutOfRangeException>();
    }
}
