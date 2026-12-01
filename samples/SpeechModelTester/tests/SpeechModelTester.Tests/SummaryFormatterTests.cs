using System;
using SilverAssertions;
using SpeechModelTester.ModelManagement;
using SpeechModelTester.ModelRunning;
using SpeechModelTester.Output;
using Xunit;

namespace SpeechModelTester.Tests;

/// <summary>The summary at the end of a run, laid out line for line.</summary>
public class SummaryFormatterTests
{
    /// <summary>A whole summary, exactly.</summary>
    [Fact]
    public void Format_lays_out_every_line()
    {
        //Arrange
        RunSummary summary = CreateSummary();

        //Act
        string text = SummaryFormatter.Format(summary);

        //Assert
        string expected = string.Join(Environment.NewLine, new[]
        {
            "summary",
            "  model             maya1 (Maya1 by Maya Research)",
            "  revisions         maya-research/maya1 @ b1b9b38ca9decbfcfd6c98ea93dd502bfd0f9572",
            "                    hubertsiuzdak/snac_24khz @ d73ad176a12188fcf4f360ba3bf2c2fbbe8f58ec",
            "  text              46 characters",
            "  language          (not used by this model)",
            "  seed              1234 (from the settings file)",
            "  output            /work/output/maya1-test.wav (169 KB)",
            "  format            pcm16 (16-bit integer PCM), mono",
            "  sample rate       24,000 Hz",
            "  audio duration    3.52 s",
            "  tokens            289 generated (287 audio, 2 discarded), 40 prompt",
            "  retries           0",
            "  codec frames      41",
            "  finished          end of speech",
            "  model  prompt     0.12 s",
            "         tokens     5.60 s (51.6 tokens/s)",
            "         decode     1.20 s (0.34 x the audio duration)",
            "         total      6.95 s",
            "  time  acquire     0.12 s (already in the store)",
            "        setup       0.00 s (already done)",
            "        load        2.31 s",
            "        generate    7.04 s",
            "        write       0.01 s",
            "        total       9.48 s",
            "  real-time factor  2.00 (generation time / audio duration; below 1 is faster than real time)",
            string.Empty
        });
        text.Should().Be(expected);
    }

    /// <summary>A chosen seed says how to repeat the run.</summary>
    [Fact]
    public void Format_says_how_to_repeat_a_run_with_a_chosen_seed()
    {
        //Arrange
        RunSummary summary = CreateSummary();
        summary.Seed = 987654321u;
        summary.SeedWasChosen = true;

        //Act
        string text = SummaryFormatter.Format(summary);

        //Assert
        text.Should().Contain(
            "  seed              987654321 (chosen at random; put \"seed\": 987654321 in the settings file to repeat this run)");
    }

    /// <summary>
    /// The language line says whether the model used it, and which language it was handed when that is not what
    /// the settings file wrote ("English" is handed on as "en"); "auto", or none, leaves it to the model.
    /// </summary>
    [Theory]
    [InlineData(true, "English", null, "English")]
    [InlineData(true, "en", "en", "en")]
    [InlineData(true, "English", "en", "en (written \"English\")")]
    [InlineData(true, "en-US", "en", "en (written \"en-US\")")]
    [InlineData(true, "Auto", "auto", "auto (the model decides)")]
    [InlineData(true, null, null, "(not set; the model decides)")]
    [InlineData(false, "English", null, "English (ignored: maya1 does not take a language)")]
    [InlineData(false, null, null, "(not used by this model)")]
    public void Format_says_whether_the_language_was_used(bool usesLanguage, string language, string used, string expected)
    {
        //Arrange
        RunSummary summary = CreateSummary();
        summary.ModelUsesLanguage = usesLanguage;
        summary.Language = language;
        summary.LanguageUsed = used;

        //Act
        string text = SummaryFormatter.Format(summary);

        //Assert
        text.Should().Contain("  language          " + expected + Environment.NewLine);
    }

    /// <summary>
    /// A model's retries are always said once it generated tokens - "0" in a normal run, and what they mean when
    /// there were any - and so is what one of its tokens is, when that is known.
    /// </summary>
    [Fact]
    public void Format_says_the_retries_and_what_a_token_is()
    {
        //Arrange
        RunSummary normal = CreateSummary();
        normal.TokenUnit = "one SNAC code (7 make one 85.3 ms frame)";
        RunSummary retried = CreateSummary();
        retried.ModelName = "voxcpm2";
        retried.TokenUnit = "one 0.16 s patch (4 latent frames of 40 ms)";
        retried.Stats = new SpeechGenerationStats(21, 160, "end of speech") { AudioTokens = 30, DiscardedTokens = 130, Retries = 1 };
        RunSummary unknown = CreateSummary();

        //Act
        string normalText = SummaryFormatter.Format(normal);
        string retriedText = SummaryFormatter.Format(retried);
        string unknownText = SummaryFormatter.Format(unknown);

        //Assert
        normalText.Should().Contain("  token unit        one SNAC code (7 make one 85.3 ms frame)" + Environment.NewLine);
        normalText.Should().Contain("  retries           0" + Environment.NewLine);
        retriedText.Should().Contain("  tokens            160 generated (30 audio, 130 discarded), 21 prompt");
        retriedText.Should().Contain("  token unit        one 0.16 s patch (4 latent frames of 40 ms)");
        retriedText.Should().Contain("  retries           1 (an attempt the model never ended was thrown away and run again "
            + "with the next seed; its tokens are the discarded ones)");
        unknownText.Should().NotContain("token unit");
        SummaryFormatter.DescribeGeneration(new SpeechResult(new float[48_000], 48_000, 1, retried.Stats))
            .Should().Be("1.00 s of audio at 48,000 Hz; 160 tokens, 1 retry; end of speech");
    }

    /// <summary>One repository is "revision", a 32-bit file says so, and a download and a setup that ran are said.</summary>
    [Fact]
    public void Format_words_a_single_revision_a_float_file_a_download_and_a_setup_that_ran()
    {
        //Arrange
        RunSummary summary = CreateSummary();
        summary.Revisions = new[] { "openbmb/VoxCPM2 @ 7936080b41163874f38610f46f438e2c0757f9fd" };
        summary.WavFormat = AudioSampleFormat.Float32;
        summary.ChannelCount = 2;
        summary.DownloadedAny = true;
        summary.SetupOutcome = SetupOutcome.Ran;

        //Act
        string text = SummaryFormatter.Format(summary);

        //Assert
        text.Should().Contain("  revision          openbmb/VoxCPM2 @ 7936080b41163874f38610f46f438e2c0757f9fd");
        text.Should().Contain("  format            float32 (32-bit IEEE float), stereo");
        text.Should().Contain("(downloaded)");
        text.Should().Contain("(ran)");
    }

    /// <summary>
    /// With no audio there is nothing to divide by, and with no statistics there is no token, frame, finish
    /// or model-timing line.
    /// </summary>
    [Fact]
    public void Format_has_no_real_time_factor_without_audio_and_no_model_lines_without_statistics()
    {
        //Arrange
        RunSummary summary = CreateSummary();
        summary.AudioDuration = TimeSpan.Zero;
        summary.Stats = SpeechGenerationStats.None;

        //Act
        string text = SummaryFormatter.Format(summary);

        //Assert
        summary.RealTimeFactor.Should().BeNull();
        text.Should().Contain("  real-time factor  - (no audio)");
        text.Should().NotContain("tokens");
        text.Should().NotContain("codec frames");
        text.Should().NotContain("finished");
        text.Should().NotContain("prompt");
        text.Should().NotContain("decode");
        text.Should().NotContain("WARNING");
    }

    /// <summary>A model with no token stage shows its codec time and its total, and nothing about tokens.</summary>
    [Fact]
    public void Format_shows_only_the_codec_and_total_for_a_model_without_tokens()
    {
        //Arrange
        RunSummary summary = CreateSummary();
        summary.Stats = new SpeechGenerationStats(0, 0, null)
        {
            DecodeDuration = TimeSpan.FromSeconds(1.76),
            TotalDuration = TimeSpan.FromSeconds(2)
        };

        //Act
        string text = SummaryFormatter.Format(summary);

        //Assert
        text.Should().Contain("  model  decode     1.76 s (0.50 x the audio duration)" + Environment.NewLine
            + "         total      2.00 s" + Environment.NewLine);
        text.Should().NotContain("tokens");
    }

    /// <summary>Audio cut off by a limit is a WARNING line that says what to do about it.</summary>
    [Fact]
    public void Format_warns_about_truncated_audio()
    {
        //Arrange
        RunSummary summary = CreateSummary();
        summary.Stats = new SpeechGenerationStats(40, 2048, "token limit reached (max_new_tokens)") { IsTruncated = true };

        //Act
        string text = SummaryFormatter.Format(summary);

        //Assert
        text.Should().Contain("  finished          token limit reached (max_new_tokens)" + Environment.NewLine
            + "  WARNING           the audio is TRUNCATED - generation stopped at a limit (token limit reached (max_new_tokens))"
            + " before the model ended the speech, so it stops mid-word. Split the text into shorter pieces, or raise"
            + " \"generation\": {\"max_new_tokens\": ...}." + Environment.NewLine);
        SummaryFormatter.DescribeTruncation(CreateSummary().Stats).Should().BeNull();
    }

    /// <summary>The line printed as soon as a generation is done.</summary>
    [Fact]
    public void DescribeGeneration_says_how_much_audio_and_at_what_rate()
    {
        //Arrange
        var audio = new SpeechResult(new float[84_480], 24_000, 1, CreateSummary().Stats);
        var silent = new SpeechResult(new float[48_000], 48_000, 1, null);

        //Act
        string line = SummaryFormatter.DescribeGeneration(audio);

        //Assert
        line.Should().Be("3.52 s of audio at 24,000 Hz; 289 tokens at 51.6 tokens/s, 41 codec frames; end of speech");
        SummaryFormatter.DescribeGeneration(silent).Should().Be("1.00 s of audio at 48,000 Hz");
    }

    /// <summary>The real-time factor is the generation time over the audio's length.</summary>
    [Fact]
    public void RealTimeFactor_is_generation_time_over_audio_duration()
    {
        //Arrange
        RunSummary summary = CreateSummary();
        summary.Timings.Generate = TimeSpan.FromSeconds(1);
        summary.AudioDuration = TimeSpan.FromSeconds(4);

        //Assert
        summary.RealTimeFactor.Should().Be(0.25);
    }

    /// <summary>
    /// A summary of a Maya1 run.
    /// </summary>
    /// <returns>The summary.</returns>
    private static RunSummary CreateSummary()
    {
        return new RunSummary
        {
            ModelName = "maya1",
            ModelDescription = "Maya1 by Maya Research",
            Revisions = new[]
            {
                "maya-research/maya1 @ b1b9b38ca9decbfcfd6c98ea93dd502bfd0f9572",
                "hubertsiuzdak/snac_24khz @ d73ad176a12188fcf4f360ba3bf2c2fbbe8f58ec"
            },
            TextLength = 46,
            Language = null,
            ModelUsesLanguage = false,
            Seed = 1234u,
            SeedWasChosen = false,
            OutputPath = "/work/output/maya1-test.wav",
            OutputBytes = 168_998L,
            WavFormat = AudioSampleFormat.Pcm16,
            SampleRate = 24_000,
            ChannelCount = 1,
            AudioDuration = TimeSpan.FromSeconds(3.52),
            Stats = new SpeechGenerationStats(40, 289, "end of speech")
            {
                AudioTokens = 287,
                DiscardedTokens = 2,
                CodecFrames = 41,
                PromptDuration = TimeSpan.FromSeconds(0.12),
                GenerationDuration = TimeSpan.FromSeconds(5.6),
                DecodeDuration = TimeSpan.FromSeconds(1.2),
                TotalDuration = TimeSpan.FromSeconds(6.95)
            },
            DownloadedAny = false,
            SetupOutcome = SetupOutcome.AlreadyDone,
            Timings = new PhaseTimings
            {
                Acquire = TimeSpan.FromSeconds(0.12),
                Setup = TimeSpan.Zero,
                Load = TimeSpan.FromSeconds(2.31),
                Generate = TimeSpan.FromSeconds(7.04),
                Write = TimeSpan.FromSeconds(0.01)
            }
        };
    }
}
