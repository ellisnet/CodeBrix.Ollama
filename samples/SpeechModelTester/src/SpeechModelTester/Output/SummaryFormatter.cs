using System;
using System.Globalization;
using System.Text;
using SpeechModelTester.ModelManagement;
using SpeechModelTester.ModelRunning;

namespace SpeechModelTester.Output;

/// <summary>
/// Lays the summary of a run out as aligned lines of plain text, the same on every machine.
/// </summary>
internal static class SummaryFormatter
{
    /// <summary>The width of the label column.</summary>
    private const int LabelWidth = 18;

    /// <summary>
    /// Formats a summary.
    /// </summary>
    /// <param name="summary">The summary.</param>
    /// <returns>The lines, each ending in a newline.</returns>
    public static string Format(RunSummary summary)
    {
        ArgumentNullException.ThrowIfNull(summary);

        var text = new StringBuilder();
        text.AppendLine("summary");
        Line(text, "model", summary.ModelName + (summary.ModelDescription == null ? string.Empty : " (" + summary.ModelDescription + ")"));

        if (summary.Revisions.Count == 0)
        {
            Line(text, "revision", "(none)");
        }
        for (int index = 0; index < summary.Revisions.Count; index++)
        {
            Line(text, index == 0 ? (summary.Revisions.Count == 1 ? "revision" : "revisions") : string.Empty, summary.Revisions[index]);
        }

        Line(text, "text", HumanFormat.Number(summary.TextLength) + (summary.TextLength == 1 ? " character" : " characters"));
        Line(text, "language", DescribeLanguage(summary));
        Line(text, "seed", DescribeSeed(summary));
        Line(text, "output", summary.OutputPath + " (" + HumanFormat.Bytes(summary.OutputBytes) + ")");
        Line(text, "format", DescribeFormat(summary.WavFormat) + ", " + DescribeChannels(summary.ChannelCount));
        Line(text, "sample rate", HumanFormat.Number(summary.SampleRate) + " Hz");
        Line(text, "audio duration", HumanFormat.Duration(summary.AudioDuration));
        SpeechGenerationStats stats = summary.Stats ?? SpeechGenerationStats.None;
        if (stats.GeneratedTokens > 0)
        {
            Line(text, "tokens", DescribeTokens(stats));
            if (summary.TokenUnit != null)
            {
                Line(text, "token unit", summary.TokenUnit);
            }
            Line(text, "retries", DescribeRetries(stats));
        }
        if (stats.CodecFrames > 0)
        {
            Line(text, "codec frames", HumanFormat.Number(stats.CodecFrames));
        }
        if (stats.FinishReason != null)
        {
            Line(text, "finished", stats.FinishReason);
        }
        string truncation = DescribeTruncation(stats);
        if (truncation != null)
        {
            Line(text, "WARNING", truncation);
        }
        if (stats.HasTimings)
        {
            AppendModelTimings(text, stats, summary.AudioDuration);
        }

        PhaseTimings timings = summary.Timings ?? new PhaseTimings();
        Line(text, "time  acquire", HumanFormat.Duration(timings.Acquire)
            + (summary.DownloadedAny ? " (downloaded)" : " (already in the store)"));
        Line(text, "      setup", HumanFormat.Duration(timings.Setup)
            + (summary.SetupOutcome == SetupOutcome.AlreadyDone ? " (already done)" : " (ran)"));
        Line(text, "      load", HumanFormat.Duration(timings.Load));
        Line(text, "      generate", HumanFormat.Duration(timings.Generate));
        Line(text, "      write", HumanFormat.Duration(timings.Write));
        Line(text, "      total", HumanFormat.Duration(timings.Total));

        double? factor = summary.RealTimeFactor;
        Line(text, "real-time factor", factor.HasValue
            ? factor.Value.ToString("0.00", CultureInfo.InvariantCulture)
                + " (generation time / audio duration; below 1 is faster than real time)"
            : "- (no audio)");

        return text.ToString();
    }

    /// <summary>
    /// One line about a generation, printed as soon as it is done.
    /// </summary>
    /// <param name="audio">The generation's audio.</param>
    /// <returns>For example "3.52 s of audio at 24,000 Hz; 345 tokens at 107.5 tokens/s, 49 codec frames; end of speech".</returns>
    public static string DescribeGeneration(SpeechResult audio)
    {
        ArgumentNullException.ThrowIfNull(audio);
        SpeechGenerationStats stats = audio.Stats;

        var line = new StringBuilder();
        line.Append(HumanFormat.Duration(audio.Duration)).Append(" of audio at ")
            .Append(HumanFormat.Number(audio.SampleRate)).Append(" Hz");
        if (stats.GeneratedTokens > 0)
        {
            line.Append("; ").Append(HumanFormat.Number(stats.GeneratedTokens)).Append(" tokens");
            if (stats.TokensPerSecond > 0d)
            {
                line.Append(" at ").Append(stats.TokensPerSecond.ToString("0.0", CultureInfo.InvariantCulture))
                    .Append(" tokens/s");
            }
        }
        if (stats.CodecFrames > 0)
        {
            line.Append(", ").Append(HumanFormat.Number(stats.CodecFrames)).Append(" codec frames");
        }
        if (stats.Retries > 0)
        {
            line.Append(", ").Append(HumanFormat.Number(stats.Retries)).Append(stats.Retries == 1 ? " retry" : " retries");
        }
        if (stats.FinishReason != null)
        {
            line.Append("; ").Append(stats.FinishReason);
        }

        return line.ToString();
    }

    /// <summary>
    /// What to say when the audio was cut off by a limit rather than ended by the model.
    /// </summary>
    /// <param name="stats">The generation's statistics.</param>
    /// <returns>The warning, or <see langword="null"/> when the audio is whole.</returns>
    public static string DescribeTruncation(SpeechGenerationStats stats)
    {
        if (stats == null || !stats.IsTruncated)
        {
            return null;
        }

        return "the audio is TRUNCATED - generation stopped at a limit"
            + (stats.FinishReason == null ? string.Empty : " (" + stats.FinishReason + ")")
            + " before the model ended the speech, so it stops mid-word. Split the text into shorter pieces, or raise \"generation\": {\"max_new_tokens\": ...}.";
    }

    /// <summary>
    /// The name a settings file uses for a WAV sample format, with what it means.
    /// </summary>
    /// <param name="format">The format.</param>
    /// <returns>For example "pcm16 (16-bit integer PCM)".</returns>
    public static string DescribeFormat(AudioSampleFormat format)
    {
        return format == AudioSampleFormat.Float32
            ? "float32 (32-bit IEEE float)"
            : "pcm16 (16-bit integer PCM)";
    }

    /// <summary>
    /// Appends one aligned line.
    /// </summary>
    /// <param name="text">Where the line goes.</param>
    /// <param name="label">The label, or empty for a continuation line.</param>
    /// <param name="value">The value.</param>
    private static void Line(StringBuilder text, string label, string value)
    {
        text.Append("  ").Append(label.PadRight(LabelWidth)).Append(value).AppendLine();
    }

    /// <summary>
    /// The token counts: generated, how many became audio, how many did not, and the prompt.
    /// </summary>
    /// <param name="stats">The statistics.</param>
    /// <returns>For example "345 generated (343 audio, 2 discarded), 12 prompt".</returns>
    private static string DescribeTokens(SpeechGenerationStats stats)
    {
        var value = new StringBuilder();
        value.Append(HumanFormat.Number(stats.GeneratedTokens)).Append(" generated");
        if (stats.AudioTokens > 0 || stats.DiscardedTokens > 0)
        {
            value.Append(" (").Append(HumanFormat.Number(stats.AudioTokens)).Append(" audio, ")
                .Append(HumanFormat.Number(stats.DiscardedTokens)).Append(" discarded)");
        }
        if (stats.PromptTokens > 0)
        {
            value.Append(", ").Append(HumanFormat.Number(stats.PromptTokens)).Append(" prompt");
        }
        return value.ToString();
    }

    /// <summary>
    /// How many attempts the model threw away and ran again, and what that means.
    /// </summary>
    /// <param name="stats">The statistics.</param>
    /// <returns>"0", or for example "1 (an attempt the model never ended was thrown away and run again with the next seed; its tokens are the discarded ones)".</returns>
    private static string DescribeRetries(SpeechGenerationStats stats)
    {
        if (stats.Retries == 0)
        {
            return "0";
        }

        return HumanFormat.Number(stats.Retries)
            + (stats.Retries == 1
                ? " (an attempt the model never ended was thrown away and run again with the next seed; its tokens are the discarded ones)"
                : " (attempts the model never ended were thrown away and run again with the next seeds; their tokens are the discarded ones)");
    }

    /// <summary>
    /// The model's own timings: the prompt, the tokens, the codec and the whole synthesis.
    /// </summary>
    /// <param name="text">Where the lines go.</param>
    /// <param name="stats">The statistics.</param>
    /// <param name="audioDuration">How long the audio plays for, to compare the codec's time with.</param>
    private static void AppendModelTimings(StringBuilder text, SpeechGenerationStats stats, TimeSpan audioDuration)
    {
        string first = "model  ";
        if (stats.GeneratedTokens > 0)
        {
            Line(text, first + "prompt", HumanFormat.Duration(stats.PromptDuration));
            first = "       ";
            Line(text, first + "tokens", HumanFormat.Duration(stats.GenerationDuration)
                + (stats.TokensPerSecond > 0d
                    ? " (" + stats.TokensPerSecond.ToString("0.0", CultureInfo.InvariantCulture) + " tokens/s)"
                    : string.Empty));
        }
        Line(text, first + "decode", HumanFormat.Duration(stats.DecodeDuration)
            + (audioDuration > TimeSpan.Zero
                ? " (" + (stats.DecodeDuration.TotalSeconds / audioDuration.TotalSeconds).ToString("0.00", CultureInfo.InvariantCulture)
                    + " x the audio duration)"
                : string.Empty));
        Line(text, "       total", HumanFormat.Duration(stats.TotalDuration));
    }

    /// <summary>
    /// The language line: what was given, and whether the model uses it.
    /// </summary>
    /// <param name="summary">The summary.</param>
    /// <returns>The value.</returns>
    private static string DescribeLanguage(RunSummary summary)
    {
        if (!summary.ModelUsesLanguage)
        {
            return summary.Language == null
                ? "(not used by this model)"
                : summary.Language + " (ignored: " + summary.ModelName + " does not take a language)";
        }

        string used = summary.LanguageUsed ?? summary.Language;
        if (used == null)
        {
            return "(not set; the model decides)";
        }
        if (string.Equals(used, "auto", StringComparison.OrdinalIgnoreCase))
        {
            return "auto (the model decides)";
        }

        return summary.Language != null && !string.Equals(summary.Language, used, StringComparison.Ordinal)
            ? used + " (written \"" + summary.Language + "\")"
            : used;
    }

    /// <summary>
    /// The seed line: the seed, and where it came from.
    /// </summary>
    /// <param name="summary">The summary.</param>
    /// <returns>The value.</returns>
    private static string DescribeSeed(RunSummary summary)
    {
        string seed = summary.Seed.ToString(CultureInfo.InvariantCulture);
        return summary.SeedWasChosen
            ? seed + " (chosen at random; put \"seed\": " + seed + " in the settings file to repeat this run)"
            : seed + " (from the settings file)";
    }

    /// <summary>
    /// The channel count as a word.
    /// </summary>
    /// <param name="channels">How many channels.</param>
    /// <returns>"mono", "stereo" or "N channels".</returns>
    private static string DescribeChannels(int channels)
    {
        switch (channels)
        {
            case 1:
                return "mono";
            case 2:
                return "stereo";
            default:
                return channels.ToString(CultureInfo.InvariantCulture) + " channels";
        }
    }
}
