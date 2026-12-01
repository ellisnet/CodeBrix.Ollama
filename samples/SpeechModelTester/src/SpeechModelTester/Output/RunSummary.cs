using System;
using System.Collections.Generic;
using SpeechModelTester.ModelManagement;
using SpeechModelTester.ModelRunning;

namespace SpeechModelTester.Output;

/// <summary>Everything the summary at the end of a successful run reports.</summary>
internal sealed class RunSummary
{
    /// <summary>Gets or sets the model's name, for example <c>maya1</c>.</summary>
    public string ModelName { get; set; }

    /// <summary>Gets or sets the model's display name and publisher, for example "Maya1 by Maya Research".</summary>
    public string ModelDescription { get; set; }

    /// <summary>Gets or sets every repository and its pinned commit, as "repository @ commit".</summary>
    public IReadOnlyList<string> Revisions { get; set; } = Array.Empty<string>();

    /// <summary>Gets or sets how many characters the text is, counted as a person counts them.</summary>
    public int TextLength { get; set; }

    /// <summary>Gets or sets the language as the settings file wrote it, or <see langword="null"/> when none was given.</summary>
    public string Language { get; set; }

    /// <summary>
    /// Gets or sets the language the model was handed - a code such as "en", or "auto" - or
    /// <see langword="null"/> when it was handed none.
    /// </summary>
    public string LanguageUsed { get; set; }

    /// <summary>Gets or sets whether the model takes a language.</summary>
    public bool ModelUsesLanguage { get; set; }

    /// <summary>Gets or sets the seed the run used.</summary>
    public uint Seed { get; set; }

    /// <summary>Gets or sets whether the seed was chosen at random, as opposed to read from the settings file.</summary>
    public bool SeedWasChosen { get; set; }

    /// <summary>Gets or sets the WAV file, as an absolute path.</summary>
    public string OutputPath { get; set; }

    /// <summary>Gets or sets the size of the WAV file in bytes.</summary>
    public long OutputBytes { get; set; }

    /// <summary>Gets or sets how the WAV file stores its samples.</summary>
    public AudioSampleFormat WavFormat { get; set; }

    /// <summary>Gets or sets samples per second per channel.</summary>
    public int SampleRate { get; set; }

    /// <summary>Gets or sets how many channels there are.</summary>
    public int ChannelCount { get; set; }

    /// <summary>Gets or sets how long the audio plays for.</summary>
    public TimeSpan AudioDuration { get; set; }

    /// <summary>
    /// Gets or sets what the model reported about the generation: token counts, codec frames, its own
    /// timings, why it stopped and whether the audio was cut off. Never <see langword="null"/>.
    /// </summary>
    public SpeechGenerationStats Stats { get; set; } = SpeechGenerationStats.None;

    /// <summary>
    /// Gets or sets what one generated token is for this model, for example "one 0.16 s patch", or
    /// <see langword="null"/> when that is not known.
    /// </summary>
    public string TokenUnit { get; set; }

    /// <summary>Gets or sets whether any repository was downloaded on this run.</summary>
    public bool DownloadedAny { get; set; }

    /// <summary>Gets or sets what the one-time setup did on this run.</summary>
    public SetupOutcome SetupOutcome { get; set; }

    /// <summary>Gets or sets how long each phase took.</summary>
    public PhaseTimings Timings { get; set; } = new PhaseTimings();

    /// <summary>
    /// Gets the real-time factor: the time generating took divided by how long the audio plays for, so that
    /// below 1 is faster than real time. <see langword="null"/> when there is no audio to divide by.
    /// </summary>
    public double? RealTimeFactor
    {
        get
        {
            return AudioDuration > TimeSpan.Zero
                ? Timings.Generate.TotalSeconds / AudioDuration.TotalSeconds
                : null;
        }
    }
}
