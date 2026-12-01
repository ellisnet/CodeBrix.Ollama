using System;
using System.IO;
using System.Threading.Tasks;
using SilverAssertions;
using Xunit;

namespace CodeBrix.Ollama.ModelRunner.Tests;

/// <summary>
/// The public speech contract's own rules: a request's seed, a result's length and duration and its WAV forms,
/// what a model's metadata promises, how a language is matched, and how a fresh seed is drawn.
/// </summary>
public sealed class SpeechContractTests
{
    /// <summary>The native engine's sentinel is refused as a seed, as it is everywhere else in the library.</summary>
    [Fact]
    public void SpeechRequest_refuses_the_reserved_seed()
    {
        //Arrange
        SpeechRequest request = new SpeechRequest("Hello.");
        Action act = () => request.Seed = uint.MaxValue;

        //Act and assert
        act.Should().Throw<ArgumentOutOfRangeException>().Which.ParamName.Should().Be("Seed");
        request.Seed = 4294967294u;
        request.Seed.Should().Be(4294967294u);
        request.Seed = null;
        request.Seed.Should().BeNull();
    }

    /// <summary>A result knows its frame count and duration, and when it was cut off.</summary>
    [Fact]
    public void SpeechResult_reports_its_length_and_whether_it_was_cut_off()
    {
        //Arrange and act
        SpeechResult whole = new SpeechResult(new float[48000], 24000, 1, 5u, FinishReason.Stop, null);
        SpeechResult cut = new SpeechResult(new float[48000], 48000, 2, 5u, FinishReason.Length, null);

        //Assert
        whole.FrameCount.Should().Be(48000L);
        whole.Duration.Should().Be(TimeSpan.FromSeconds(2));
        whole.IsTruncated.Should().BeFalse();
        whole.Seed.Should().Be(5u);
        whole.Statistics.Should().NotBeNull();
        cut.FrameCount.Should().Be(24000L);
        cut.Duration.Should().Be(TimeSpan.FromSeconds(0.5));
        cut.IsTruncated.Should().BeTrue();
        new SpeechResult(new float[2], 1, 1, 0u, FinishReason.ContextFull, null).IsTruncated.Should().BeTrue();
    }

    /// <summary>A result refuses samples that are not whole frames, and impossible rates and channel counts.</summary>
    [Fact]
    public void SpeechResult_refuses_what_a_wave_file_could_not_describe()
    {
        //Arrange
        Action ragged = () => _ = new SpeechResult(new float[3], 24000, 2, 0u, FinishReason.Stop, null);
        Action noRate = () => _ = new SpeechResult(new float[2], 0, 1, 0u, FinishReason.Stop, null);
        Action noChannels = () => _ = new SpeechResult(new float[2], 24000, 0, 0u, FinishReason.Stop, null);
        Action noSamples = () => _ = new SpeechResult(null, 24000, 1, 0u, FinishReason.Stop, null);

        //Act and assert
        ragged.Should().Throw<ArgumentException>();
        noRate.Should().Throw<ArgumentOutOfRangeException>();
        noChannels.Should().Throw<ArgumentOutOfRangeException>();
        noSamples.Should().Throw<ArgumentNullException>();
    }

    /// <summary>A result's WAV forms are the WAV writer's, at the result's own rate and channels.</summary>
    [Fact]
    public async Task SpeechResult_writes_the_same_wave_file_as_the_writer()
    {
        //Arrange
        float[] samples = { 0f, 0.5f, -0.5f, 1f };
        SpeechResult result = new SpeechResult(samples, 24000, 1, 1u, FinishReason.Stop, null);
        using TempScratchDirectory scratch = new TempScratchDirectory();
        string path = scratch.Combine("speech.wav");

        //Act
        byte[] pcm = result.ToWave();
        byte[] floats = result.ToWave(WaveSampleFormat.Float32);
        await result.SaveAsync(path, WaveSampleFormat.Float32, TestContext.Current.CancellationToken);

        //Assert
        pcm.Should().Equal(WaveFile.Write(samples, 24000, 1, WaveSampleFormat.Pcm16));
        floats.Should().Equal(WaveFile.Write(samples, 24000, 1, WaveSampleFormat.Float32));
        (await File.ReadAllBytesAsync(path, TestContext.Current.CancellationToken)).Should().Equal(floats);
    }

    /// <summary>Metadata keeps copies of its lists and refuses an impossible shape.</summary>
    [Fact]
    public void SpeechModelMetadata_copies_its_lists_and_checks_its_shape()
    {
        //Arrange
        string[] languages = { "en" };

        //Act
        SpeechModelMetadata metadata = new SpeechModelMetadata("test", 24000, 1, true, languages, null);
        languages[0] = "fr";
        Action noKind = () => _ = new SpeechModelMetadata(" ", 24000, 1, false, null, null);
        Action noRate = () => _ = new SpeechModelMetadata("test", 0, 1, false, null, null);

        //Assert
        metadata.Languages.Should().Equal("en");
        metadata.InlineTags.Should().BeEmpty();
        noKind.Should().Throw<ArgumentException>();
        noRate.Should().Throw<ArgumentOutOfRangeException>();
    }

    /// <summary>A language matches by its primary subtag, ignoring case; anything else is refused by name.</summary>
    [Theory]
    [InlineData("en")]
    [InlineData("EN")]
    [InlineData("en-GB")]
    [InlineData("en_US")]
    [InlineData(" en ")]
    [InlineData(null)]
    public void SpeechLanguage_accepts_any_form_of_a_listed_language(string language)
    {
        //Arrange
        SpeechModelMetadata metadata = new SpeechModelMetadata("test", 24000, 1, true, new[] { "en" }, null);
        Action act = () => SpeechLanguage.Require(language, metadata);

        //Act and assert
        act.Should().NotThrow();
    }

    /// <summary>A language the model does not list, or a blank one, is refused.</summary>
    [Theory]
    [InlineData("fr")]
    [InlineData("english")]
    [InlineData("")]
    [InlineData("-GB")]
    public void SpeechLanguage_refuses_a_language_the_model_does_not_list(string language)
    {
        //Arrange
        SpeechModelMetadata metadata = new SpeechModelMetadata("test", 24000, 1, true, new[] { "en" }, null);
        Action act = () => SpeechLanguage.Require(language, metadata);

        //Act and assert
        act.Should().Throw<ArgumentException>().Which.ParamName.Should().Be("Language");
    }

    /// <summary>A named seed is used as it is; an unnamed one is drawn fresh, and never as the sentinel.</summary>
    [Fact]
    public void SpeechSeed_uses_a_named_seed_and_draws_a_fresh_one_otherwise()
    {
        //Arrange and act
        uint named = SpeechSeed.Resolve(77u);
        uint first = SpeechSeed.Resolve(null);
        uint second = SpeechSeed.Resolve(null);

        //Assert
        named.Should().Be(77u);
        first.Should().NotBe(uint.MaxValue);
        second.Should().NotBe(uint.MaxValue);
        (first != second || SpeechSeed.Resolve(null) != first).Should().BeTrue();
    }
}
