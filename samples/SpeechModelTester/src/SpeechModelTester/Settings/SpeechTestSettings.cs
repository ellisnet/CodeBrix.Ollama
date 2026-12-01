using System;
using System.Collections.Generic;
using SpeechModelTester.ModelRunning;

namespace SpeechModelTester.Settings;

/// <summary>
/// One run, as the settings file describes it, after every value has been checked and every relative path
/// resolved against the settings file's own folder.
/// </summary>
internal sealed class SpeechTestSettings
{
    /// <summary>
    /// Records a checked set of settings. <see cref="SettingsReader"/> is what makes one.
    /// </summary>
    /// <param name="settingsPath">The settings file, as an absolute path.</param>
    /// <param name="model">The model's name, one of the catalogue's.</param>
    /// <param name="text">The text to speak.</param>
    /// <param name="voice">The voice description.</param>
    /// <param name="language">The language, or <see langword="null"/>.</param>
    /// <param name="allowDownload">Whether a model that is not in the store may be downloaded.</param>
    /// <param name="modelStore">The store folder, as an absolute path.</param>
    /// <param name="outputPath">The WAV file to write, as an absolute path.</param>
    /// <param name="wavFormat">How the WAV file stores its samples.</param>
    /// <param name="seed">The seed, or <see langword="null"/> to choose one at random.</param>
    /// <param name="generation">The per-model generation overrides by name, or <see langword="null"/> for none.</param>
    public SpeechTestSettings(
        string settingsPath,
        string model,
        string text,
        string voice,
        string language,
        bool allowDownload,
        string modelStore,
        string outputPath,
        AudioSampleFormat wavFormat,
        uint? seed,
        IReadOnlyDictionary<string, double> generation)
    {
        SettingsPath = settingsPath;
        Model = model;
        Text = text;
        Voice = voice;
        Language = language;
        AllowDownload = allowDownload;
        ModelStore = modelStore;
        OutputPath = outputPath;
        WavFormat = wavFormat;
        Seed = seed;
        Generation = generation ?? new Dictionary<string, double>(StringComparer.Ordinal);
    }

    /// <summary>Gets the settings file, as an absolute path.</summary>
    public string SettingsPath { get; }

    /// <summary>Gets the model's name ("model").</summary>
    public string Model { get; }

    /// <summary>Gets the text to speak ("text").</summary>
    public string Text { get; }

    /// <summary>Gets the voice description ("voice").</summary>
    public string Voice { get; }

    /// <summary>Gets the language ("language"), or <see langword="null"/> when none was given.</summary>
    public string Language { get; }

    /// <summary>Gets whether a model that is not in the store may be downloaded ("allowDownload").</summary>
    public bool AllowDownload { get; }

    /// <summary>Gets the store folder ("modelStore"), as an absolute path.</summary>
    public string ModelStore { get; }

    /// <summary>Gets the WAV file to write ("output"), as an absolute path.</summary>
    public string OutputPath { get; }

    /// <summary>Gets how the WAV file stores its samples ("wavFormat").</summary>
    public AudioSampleFormat WavFormat { get; }

    /// <summary>Gets the seed ("seed"), or <see langword="null"/> to choose one at random.</summary>
    public uint? Seed { get; }

    /// <summary>Gets the per-model generation overrides ("generation") by name. Empty, never <see langword="null"/>.</summary>
    public IReadOnlyDictionary<string, double> Generation { get; }
}
