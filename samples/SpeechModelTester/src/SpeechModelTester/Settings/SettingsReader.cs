using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Text.Json;
using SpeechModelTester.ModelManagement;
using SpeechModelTester.ModelRunning;

namespace SpeechModelTester.Settings;

/// <summary>
/// Reads a settings file and checks every value in it, collecting EVERY problem rather than stopping at the
/// first, so that one run is enough to see all that is wrong.
/// </summary>
/// <remarks>
/// <para>
/// THE FILE IS JSON WITH TWO CONCESSIONS TO BEING EDITED BY HAND: comments (<c>// ...</c> and
/// <c>/* ... */</c>) are allowed and ignored, and so is a trailing comma after the last member of an
/// object. Anything else that is not JSON is refused, a key that appears twice included.
/// </para>
/// <para>
/// KEYS ARE CASE-SENSITIVE and a key this application does not know is refused, with the right spelling
/// suggested when only the case is wrong. Inside "generation" the keys are the model's business: this
/// reader checks only that each value is a finite number, and the model's loader checks the names and the
/// ranges before anything is downloaded, set up or loaded.
/// </para>
/// <para>
/// A RELATIVE PATH - "modelStore" or "output" - resolves against the folder the settings file is in, not
/// against the folder the application was started from, so a settings file means the same thing wherever
/// it is run from. A leading "~" is not expanded and is refused.
/// </para>
/// <para>
/// A null value for an optional key is the same as leaving the key out. A null value for a required key
/// is refused.
/// </para>
/// </remarks>
internal static class SettingsReader
{
    /// <summary>The model to run.</summary>
    public const string ModelKey = "model";

    /// <summary>The text to speak.</summary>
    public const string TextKey = "text";

    /// <summary>The voice description.</summary>
    public const string VoiceKey = "voice";

    /// <summary>The language, for a model that takes one.</summary>
    public const string LanguageKey = "language";

    /// <summary>Whether a model that is not in the store may be downloaded.</summary>
    public const string AllowDownloadKey = "allowDownload";

    /// <summary>The store folder.</summary>
    public const string ModelStoreKey = "modelStore";

    /// <summary>The WAV file to write.</summary>
    public const string OutputKey = "output";

    /// <summary>How the WAV file stores its samples.</summary>
    public const string WavFormatKey = "wavFormat";

    /// <summary>The seed.</summary>
    public const string SeedKey = "seed";

    /// <summary>The per-model generation overrides.</summary>
    public const string GenerationKey = "generation";

    /// <summary>The "wavFormat" value for 16-bit integer PCM, the default.</summary>
    public const string Pcm16Value = "pcm16";

    /// <summary>The "wavFormat" value for 32-bit floating point.</summary>
    public const string Float32Value = "float32";

    /// <summary>The largest seed a settings file may hold; the one above it is reserved by the native engine.</summary>
    public const uint MaximumSeed = SpeechRequest.ReservedSeed - 1u;

    /// <summary>The extension the output file must have.</summary>
    public const string WaveExtension = ".wav";

    private static readonly JsonDocumentOptions DocumentOptions = new JsonDocumentOptions
    {
        CommentHandling = JsonCommentHandling.Skip,
        AllowTrailingCommas = true,
        MaxDepth = 16
    };

    /// <summary>
    /// Gets every key a settings file may hold, in the order the help text lists them.
    /// </summary>
    public static IReadOnlyList<SettingKey> Keys { get; } = new[]
    {
        new SettingKey(ModelKey, true,
            "the model: " + string.Join(" | ", SpeechModelCatalog.Names)),
        new SettingKey(TextKey, true,
            "the text to speak; not empty. It may hold the model's own inline tags, such as <laugh>"),
        new SettingKey(VoiceKey, true,
            "the voice description; not empty (all three models design the voice from it)"),
        new SettingKey(LanguageKey, false,
            "the language: \"auto\" or a code such as \"en\" (an English name such as \"English\" is read as its code); only "
                + SpeechModelCatalog.Qwen3TtsVoiceDesignName + " uses it, and the others ignore it"),
        new SettingKey(AllowDownloadKey, true,
            "true or false: whether a model that is not in the store may be downloaded"),
        new SettingKey(ModelStoreKey, true,
            "the folder the model store lives in; created when it does not exist, but the folder it is in must"),
        new SettingKey(OutputKey, true,
            "the WAV file to write; must end in .wav, and its folder is created when it does not exist"),
        new SettingKey(WavFormatKey, false,
            "\"" + Pcm16Value + "\" (the default, 16-bit PCM) or \"" + Float32Value + "\" (32-bit float)"),
        new SettingKey(SeedKey, false,
            "a whole number from 0 to " + MaximumSeed.ToString(CultureInfo.InvariantCulture)
                + "; left out, one is chosen at random and printed"),
        new SettingKey(GenerationKey, false,
            "an object of generation overrides, name to number, for example {\"temperature\": 0.4}; see GENERATION OVERRIDES")
    };

    /// <summary>
    /// Reads and checks a settings file.
    /// </summary>
    /// <param name="path">The file, as it was typed; a relative path resolves against the current folder.</param>
    /// <returns>The checked settings.</returns>
    /// <exception cref="SettingsException">The file cannot be read, is not JSON, or holds a value that cannot be used.</exception>
    public static SpeechTestSettings Read(string path)
    {
        string fullPath = Path.GetFullPath(path);
        byte[] bytes;
        try
        {
            bytes = File.ReadAllBytes(fullPath);
        }
        catch (Exception exception) when (exception is IOException || exception is UnauthorizedAccessException)
        {
            throw new SettingsException(fullPath, new[] { "the file could not be read: " + exception.Message }, exception);
        }

        return Parse(bytes, fullPath);
    }

    /// <summary>
    /// Checks settings that were already read.
    /// </summary>
    /// <param name="json">The text of the settings file.</param>
    /// <param name="settingsPath">Where the settings file is; relative paths in it resolve against its folder.</param>
    /// <returns>The checked settings.</returns>
    /// <exception cref="SettingsException">The text is not JSON or holds a value that cannot be used.</exception>
    public static SpeechTestSettings Parse(string json, string settingsPath)
    {
        ArgumentNullException.ThrowIfNull(json);
        return Parse(System.Text.Encoding.UTF8.GetBytes(json), settingsPath);
    }

    /// <summary>
    /// Checks settings that were already read, as UTF-8 bytes.
    /// </summary>
    /// <param name="utf8">The bytes of the settings file, with or without a byte order mark.</param>
    /// <param name="settingsPath">Where the settings file is; relative paths in it resolve against its folder.</param>
    /// <returns>The checked settings.</returns>
    /// <exception cref="SettingsException">The bytes are not JSON or hold a value that cannot be used.</exception>
    public static SpeechTestSettings Parse(byte[] utf8, string settingsPath)
    {
        ArgumentNullException.ThrowIfNull(utf8);
        ArgumentNullException.ThrowIfNull(settingsPath);

        string fullPath = Path.GetFullPath(settingsPath);
        string baseDirectory = Path.GetDirectoryName(fullPath) ?? Directory.GetCurrentDirectory();

        ReadOnlyMemory<byte> content = utf8;
        if (utf8.Length >= 3 && utf8[0] == 0xEF && utf8[1] == 0xBB && utf8[2] == 0xBF)
        {
            content = content.Slice(3);
        }

        JsonDocument document;
        try
        {
            document = JsonDocument.Parse(content, DocumentOptions);
        }
        catch (JsonException exception)
        {
            throw new SettingsException(fullPath, new[] { DescribeJsonError(exception) }, exception);
        }

        using (document)
        {
            var problems = new List<string>();
            SpeechTestSettings settings = Check(document.RootElement, fullPath, baseDirectory, problems);
            if (problems.Count > 0)
            {
                throw new SettingsException(fullPath, problems);
            }
            return settings;
        }
    }

    /// <summary>
    /// Checks every value of a parsed settings file.
    /// </summary>
    /// <param name="root">The document's root.</param>
    /// <param name="settingsPath">The settings file, as an absolute path.</param>
    /// <param name="baseDirectory">The folder relative paths resolve against.</param>
    /// <param name="problems">Where problems are collected.</param>
    /// <returns>The settings, which mean nothing when a problem was collected.</returns>
    private static SpeechTestSettings Check(
        JsonElement root,
        string settingsPath,
        string baseDirectory,
        List<string> problems)
    {
        if (root.ValueKind != JsonValueKind.Object)
        {
            problems.Add("the file must hold one JSON object, { ... }, but it holds " + DescribeKind(root.ValueKind) + ".");
            return null;
        }

        var values = new Dictionary<string, JsonElement>(StringComparer.Ordinal);
        var reportedTwice = new HashSet<string>(StringComparer.Ordinal);
        foreach (JsonProperty property in root.EnumerateObject())
        {
            if (FindKey(property.Name) == null)
            {
                problems.Add(DescribeUnknownKey(property.Name));
                continue;
            }
            if (!values.TryAdd(property.Name, property.Value))
            {
                if (reportedTwice.Add(property.Name))
                {
                    problems.Add("'" + property.Name + "' appears more than once.");
                }
            }
        }

        string model = ReadRequiredText(values, ModelKey, problems);
        if (model != null && !SpeechModelCatalog.TryFind(model, out SpeechModelDefinition _))
        {
            problems.Add(
                "'" + ModelKey + "' must be one of " + string.Join(", ", SpeechModelCatalog.Names) + "; \"" + model
                    + "\" is not (names are case-sensitive).");
        }

        string text = ReadRequiredText(values, TextKey, problems);
        string voice = ReadRequiredText(values, VoiceKey, problems);
        string language = ReadOptionalText(values, LanguageKey, problems);
        bool allowDownload = ReadRequiredBoolean(values, AllowDownloadKey, problems);

        string modelStore = ReadPath(values, ModelStoreKey, baseDirectory, problems);
        if (modelStore != null)
        {
            CheckModelStore(modelStore, problems);
        }

        string output = ReadPath(values, OutputKey, baseDirectory, problems);
        if (output != null)
        {
            CheckOutput(output, problems);
        }

        AudioSampleFormat wavFormat = ReadWavFormat(values, problems);
        uint? seed = ReadSeed(values, problems);
        IReadOnlyDictionary<string, double> generation = ReadGeneration(values, problems);

        return new SpeechTestSettings(
            settingsPath,
            model,
            text,
            voice,
            language,
            allowDownload,
            modelStore,
            output,
            wavFormat,
            seed,
            generation);
    }

    /// <summary>
    /// Reads a required string that must not be blank.
    /// </summary>
    /// <param name="values">The file's values by key.</param>
    /// <param name="key">The key.</param>
    /// <param name="problems">Where problems are collected.</param>
    /// <returns>The string, or <see langword="null"/> when there is a problem.</returns>
    private static string ReadRequiredText(Dictionary<string, JsonElement> values, string key, List<string> problems)
    {
        if (!values.TryGetValue(key, out JsonElement value))
        {
            problems.Add(DescribeMissing(key));
            return null;
        }
        if (value.ValueKind != JsonValueKind.String)
        {
            problems.Add("'" + key + "' must be a string, not " + DescribeKind(value.ValueKind) + ".");
            return null;
        }

        string text = value.GetString();
        if (string.IsNullOrWhiteSpace(text))
        {
            problems.Add("'" + key + "' must not be empty.");
            return null;
        }
        return text;
    }

    /// <summary>
    /// Reads an optional string that must not be blank when it is there.
    /// </summary>
    /// <param name="values">The file's values by key.</param>
    /// <param name="key">The key.</param>
    /// <param name="problems">Where problems are collected.</param>
    /// <returns>The string, or <see langword="null"/> when it is absent, null or has a problem.</returns>
    private static string ReadOptionalText(Dictionary<string, JsonElement> values, string key, List<string> problems)
    {
        if (!values.TryGetValue(key, out JsonElement value) || value.ValueKind == JsonValueKind.Null)
        {
            return null;
        }
        if (value.ValueKind != JsonValueKind.String)
        {
            problems.Add("'" + key + "' must be a string, not " + DescribeKind(value.ValueKind) + ".");
            return null;
        }

        string text = value.GetString();
        if (string.IsNullOrWhiteSpace(text))
        {
            problems.Add("'" + key + "' must not be empty; leave it out instead.");
            return null;
        }
        return text;
    }

    /// <summary>
    /// Reads a required boolean.
    /// </summary>
    /// <param name="values">The file's values by key.</param>
    /// <param name="key">The key.</param>
    /// <param name="problems">Where problems are collected.</param>
    /// <returns>The boolean, or <see langword="false"/> when there is a problem.</returns>
    private static bool ReadRequiredBoolean(Dictionary<string, JsonElement> values, string key, List<string> problems)
    {
        if (!values.TryGetValue(key, out JsonElement value))
        {
            problems.Add(DescribeMissing(key));
            return false;
        }
        if (value.ValueKind != JsonValueKind.True && value.ValueKind != JsonValueKind.False)
        {
            problems.Add("'" + key + "' must be true or false, not " + DescribeKind(value.ValueKind) + ".");
            return false;
        }
        return value.GetBoolean();
    }

    /// <summary>
    /// Reads a required path and resolves it against the settings file's folder.
    /// </summary>
    /// <param name="values">The file's values by key.</param>
    /// <param name="key">The key.</param>
    /// <param name="baseDirectory">The folder a relative path resolves against.</param>
    /// <param name="problems">Where problems are collected.</param>
    /// <returns>The absolute path, or <see langword="null"/> when there is a problem.</returns>
    private static string ReadPath(
        Dictionary<string, JsonElement> values,
        string key,
        string baseDirectory,
        List<string> problems)
    {
        string text = ReadRequiredText(values, key, problems);
        if (text == null)
        {
            return null;
        }
        if (text.StartsWith('~'))
        {
            problems.Add(
                "'" + key + "' starts with '~', which is not expanded; write the whole path, or one relative to the settings file.");
            return null;
        }

        try
        {
            return Path.GetFullPath(Path.IsPathRooted(text) ? text : Path.Combine(baseDirectory, text));
        }
        catch (Exception exception) when (exception is ArgumentException || exception is NotSupportedException
            || exception is PathTooLongException)
        {
            problems.Add("'" + key + "' is not a usable path: " + exception.Message);
            return null;
        }
    }

    /// <summary>
    /// Checks that a store folder either exists or can be created in a folder that does. This is what stops a
    /// store on an unmounted volume - /Volumes/&lt;name&gt;/... on macOS - from being created, gigabytes and
    /// all, on the boot drive in its place.
    /// </summary>
    /// <param name="modelStore">The store folder, as an absolute path.</param>
    /// <param name="problems">Where problems are collected.</param>
    private static void CheckModelStore(string modelStore, List<string> problems)
    {
        if (File.Exists(modelStore))
        {
            problems.Add("'" + ModelStoreKey + "' names " + modelStore + ", which is a file, not a folder.");
            return;
        }
        if (Directory.Exists(modelStore))
        {
            return;
        }

        string parent = Path.GetDirectoryName(Path.TrimEndingDirectorySeparator(modelStore));
        if (parent == null || !Directory.Exists(parent))
        {
            problems.Add(
                "'" + ModelStoreKey + "' names " + modelStore + ", which does not exist, and neither does the folder "
                    + (parent ?? "(none)") + " it would be created in. Is the volume mounted?");
        }
    }

    /// <summary>
    /// Checks that an output path names a WAV file and not a folder.
    /// </summary>
    /// <param name="output">The output file, as an absolute path.</param>
    /// <param name="problems">Where problems are collected.</param>
    private static void CheckOutput(string output, List<string> problems)
    {
        if (!string.Equals(Path.GetExtension(output), WaveExtension, StringComparison.OrdinalIgnoreCase))
        {
            problems.Add("'" + OutputKey + "' must name a .wav file; " + output + " does not.");
            return;
        }
        if (Directory.Exists(output))
        {
            problems.Add("'" + OutputKey + "' names " + output + ", which is a folder, not a file.");
        }
    }

    /// <summary>
    /// Reads the optional WAV sample format.
    /// </summary>
    /// <param name="values">The file's values by key.</param>
    /// <param name="problems">Where problems are collected.</param>
    /// <returns>The format; <see cref="AudioSampleFormat.Pcm16"/> when it is absent or has a problem.</returns>
    private static AudioSampleFormat ReadWavFormat(Dictionary<string, JsonElement> values, List<string> problems)
    {
        string text = ReadOptionalText(values, WavFormatKey, problems);
        if (text == null)
        {
            return AudioSampleFormat.Pcm16;
        }
        if (string.Equals(text, Pcm16Value, StringComparison.Ordinal))
        {
            return AudioSampleFormat.Pcm16;
        }
        if (string.Equals(text, Float32Value, StringComparison.Ordinal))
        {
            return AudioSampleFormat.Float32;
        }

        problems.Add(
            "'" + WavFormatKey + "' must be \"" + Pcm16Value + "\" or \"" + Float32Value + "\"; \"" + text
                + "\" is not (values are case-sensitive).");
        return AudioSampleFormat.Pcm16;
    }

    /// <summary>
    /// Reads the optional seed.
    /// </summary>
    /// <param name="values">The file's values by key.</param>
    /// <param name="problems">Where problems are collected.</param>
    /// <returns>The seed, or <see langword="null"/> when it is absent, null or has a problem.</returns>
    private static uint? ReadSeed(Dictionary<string, JsonElement> values, List<string> problems)
    {
        if (!values.TryGetValue(SeedKey, out JsonElement value) || value.ValueKind == JsonValueKind.Null)
        {
            return null;
        }

        string range = "a whole number from 0 to " + MaximumSeed.ToString(CultureInfo.InvariantCulture);
        if (value.ValueKind != JsonValueKind.Number)
        {
            problems.Add("'" + SeedKey + "' must be " + range + ", not " + DescribeKind(value.ValueKind) + ".");
            return null;
        }
        if (!value.TryGetUInt32(out uint seed) || seed > MaximumSeed)
        {
            problems.Add("'" + SeedKey + "' must be " + range + "; " + value.GetRawText() + " is not.");
            return null;
        }
        return seed;
    }

    /// <summary>
    /// Reads the optional generation overrides: an object whose every value is a finite number.
    /// </summary>
    /// <param name="values">The file's values by key.</param>
    /// <param name="problems">Where problems are collected.</param>
    /// <returns>The overrides by name; empty when they are absent, null or have a problem.</returns>
    private static IReadOnlyDictionary<string, double> ReadGeneration(
        Dictionary<string, JsonElement> values,
        List<string> problems)
    {
        var overrides = new Dictionary<string, double>(StringComparer.Ordinal);
        if (!values.TryGetValue(GenerationKey, out JsonElement value) || value.ValueKind == JsonValueKind.Null)
        {
            return overrides;
        }
        if (value.ValueKind != JsonValueKind.Object)
        {
            problems.Add(
                "'" + GenerationKey + "' must be an object of names to numbers, not " + DescribeKind(value.ValueKind) + ".");
            return overrides;
        }

        foreach (JsonProperty property in value.EnumerateObject())
        {
            string where = "'" + GenerationKey + "." + property.Name + "'";
            if (string.IsNullOrWhiteSpace(property.Name))
            {
                problems.Add("'" + GenerationKey + "' holds an override with a blank name.");
                continue;
            }
            if (property.Value.ValueKind != JsonValueKind.Number)
            {
                problems.Add(where + " must be a number, not " + DescribeKind(property.Value.ValueKind) + ".");
                continue;
            }
            if (!property.Value.TryGetDouble(out double number) || double.IsNaN(number) || double.IsInfinity(number))
            {
                problems.Add(where + " must be a finite number; " + property.Value.GetRawText() + " is not.");
                continue;
            }
            if (!overrides.TryAdd(property.Name, number))
            {
                problems.Add(where + " appears more than once.");
            }
        }

        return overrides;
    }

    /// <summary>
    /// Finds a key by its exact spelling.
    /// </summary>
    /// <param name="name">The spelling.</param>
    /// <returns>The key, or <see langword="null"/> when there is none.</returns>
    private static SettingKey FindKey(string name)
    {
        foreach (SettingKey key in Keys)
        {
            if (string.Equals(key.Name, name, StringComparison.Ordinal))
            {
                return key;
            }
        }
        return null;
    }

    /// <summary>
    /// The problem a key this application does not know raises, with the right spelling when only the case
    /// is wrong.
    /// </summary>
    /// <param name="name">The key as it was written.</param>
    /// <returns>The problem.</returns>
    private static string DescribeUnknownKey(string name)
    {
        foreach (SettingKey key in Keys)
        {
            if (string.Equals(key.Name, name, StringComparison.OrdinalIgnoreCase))
            {
                return "'" + name + "' is not a setting; keys are case-sensitive - did you mean '" + key.Name + "'?";
            }
        }

        var names = new List<string>(Keys.Count);
        foreach (SettingKey key in Keys)
        {
            names.Add(key.Name);
        }
        return "'" + name + "' is not a setting; the settings are " + string.Join(", ", names) + ".";
    }

    /// <summary>
    /// The problem a missing required key raises, with what the key is.
    /// </summary>
    /// <param name="name">The key.</param>
    /// <returns>The problem.</returns>
    private static string DescribeMissing(string name)
    {
        SettingKey key = FindKey(name);
        return "'" + name + "' is required" + (key == null ? "." : ": " + key.Description + ".");
    }

    /// <summary>
    /// A JSON value kind as a phrase that finishes "must be a string, not ...".
    /// </summary>
    /// <param name="kind">The kind.</param>
    /// <returns>The phrase.</returns>
    private static string DescribeKind(JsonValueKind kind)
    {
        switch (kind)
        {
            case JsonValueKind.String:
                return "a string";
            case JsonValueKind.Number:
                return "a number";
            case JsonValueKind.True:
            case JsonValueKind.False:
                return "true or false";
            case JsonValueKind.Object:
                return "an object";
            case JsonValueKind.Array:
                return "an array";
            case JsonValueKind.Null:
                return "null";
            default:
                return "nothing";
        }
    }

    /// <summary>
    /// The problem a file that is not JSON raises, with a line and a column counted from one.
    /// </summary>
    /// <param name="exception">What the JSON reader raised.</param>
    /// <returns>The problem.</returns>
    private static string DescribeJsonError(JsonException exception)
    {
        string reason = exception.Message ?? "it is malformed";
        int marker = reason.IndexOf(" LineNumber:", StringComparison.Ordinal);
        if (marker > 0)
        {
            reason = reason.Substring(0, marker);
        }

        string where = exception.LineNumber.HasValue
            ? " at line " + (exception.LineNumber.Value + 1).ToString(CultureInfo.InvariantCulture)
                + ", column " + ((exception.BytePositionInLine ?? 0L) + 1L).ToString(CultureInfo.InvariantCulture)
            : string.Empty;
        return "it is not valid JSON" + where + ": " + reason.Trim();
    }
}
