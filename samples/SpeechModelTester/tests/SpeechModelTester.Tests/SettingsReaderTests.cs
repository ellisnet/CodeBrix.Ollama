using System;
using System.Collections.Generic;
using System.IO;
using System.Text;
using System.Text.Json;
using SilverAssertions;
using SpeechModelTester.ModelRunning;
using SpeechModelTester.Settings;
using Xunit;

namespace SpeechModelTester.Tests;

/// <summary>
/// Reading and checking a settings file: every key, the defaults, relative paths, and every way a file can
/// be wrong - each problem naming its key, and all of them reported at once.
/// </summary>
public class SettingsReaderTests : IDisposable
{
    private readonly TempDirectory _folder = new TempDirectory();
    private readonly string _settingsPath;
    private readonly string _store;

    /// <summary>Creates a folder with a store folder in it, and a settings path beside it.</summary>
    public SettingsReaderTests()
    {
        _store = _folder.Combine("store");
        Directory.CreateDirectory(_store);
        _settingsPath = _folder.Combine("config", "settings.json");
        Directory.CreateDirectory(Path.GetDirectoryName(_settingsPath));
    }

    /// <summary>Every required key that is missing is reported, naming it.</summary>
    public static TheoryData<string> RequiredKeys() =>
        new TheoryData<string> { "model", "text", "voice", "allowDownload", "modelStore", "output" };

    /// <summary>Deletes the folder.</summary>
    public void Dispose()
    {
        _folder.Dispose();
    }

    /// <summary>A file with every key set is read value for value.</summary>
    [Fact]
    public void Parse_reads_every_key()
    {
        //Arrange
        Dictionary<string, object> settings = Valid();
        settings["language"] = "English";
        settings["model"] = "qwen3-tts-voicedesign";
        settings["wavFormat"] = "float32";
        settings["seed"] = 4294967294L;
        settings["allowDownload"] = true;
        settings["generation"] = new Dictionary<string, object> { ["temperature"] = 0.4, ["max_new_tokens"] = 2048 };

        //Act
        SpeechTestSettings read = Parse(settings);

        //Assert
        read.SettingsPath.Should().Be(_settingsPath);
        read.Model.Should().Be("qwen3-tts-voicedesign");
        read.Text.Should().Be("Hello there.");
        read.Voice.Should().Be("A calm voice.");
        read.Language.Should().Be("English");
        read.AllowDownload.Should().BeTrue();
        read.ModelStore.Should().Be(_store);
        read.WavFormat.Should().Be(AudioSampleFormat.Float32);
        read.Seed.Should().Be(4294967294u);
        read.Generation.Should().HaveCount(2);
        read.Generation["temperature"].Should().Be(0.4);
        read.Generation["max_new_tokens"].Should().Be(2048d);
    }

    /// <summary>What is left out takes its default: 16-bit PCM, a random seed, no language and no overrides.</summary>
    [Fact]
    public void Parse_applies_the_defaults()
    {
        //Act
        SpeechTestSettings read = Parse(Valid());

        //Assert
        read.WavFormat.Should().Be(AudioSampleFormat.Pcm16);
        read.Seed.Should().BeNull();
        read.Language.Should().BeNull();
        read.Generation.Should().BeEmpty();
        read.AllowDownload.Should().BeFalse();
    }

    /// <summary>A null for an optional key is the same as leaving it out.</summary>
    [Fact]
    public void Parse_reads_null_for_an_optional_key_as_left_out()
    {
        //Arrange
        Dictionary<string, object> settings = Valid();
        settings["language"] = null;
        settings["wavFormat"] = null;
        settings["seed"] = null;
        settings["generation"] = null;

        //Act
        SpeechTestSettings read = Parse(settings);

        //Assert
        read.Language.Should().BeNull();
        read.WavFormat.Should().Be(AudioSampleFormat.Pcm16);
        read.Seed.Should().BeNull();
        read.Generation.Should().BeEmpty();
    }

    /// <summary>
    /// A relative output and a relative store resolve against the settings file's folder, not against the
    /// folder the application happens to be started from.
    /// </summary>
    [Fact]
    public void Parse_resolves_relative_paths_against_the_settings_files_folder()
    {
        //Arrange
        Dictionary<string, object> settings = Valid();
        settings["output"] = "../output/maya1-test.wav";
        settings["modelStore"] = "../store";

        //Act
        SpeechTestSettings read = Parse(settings);

        //Assert
        read.OutputPath.Should().Be(_folder.Combine("output", "maya1-test.wav"));
        read.ModelStore.Should().Be(_store);
    }

    /// <summary>An absolute path is kept as it is.</summary>
    [Fact]
    public void Parse_keeps_an_absolute_path()
    {
        //Arrange
        Dictionary<string, object> settings = Valid();
        string output = _folder.Combine("elsewhere", "a.WAV");
        settings["output"] = output;

        //Act
        SpeechTestSettings read = Parse(settings);

        //Assert
        read.OutputPath.Should().Be(output);
    }

    /// <summary>A store folder that does not exist yet is fine when the folder it would be created in does.</summary>
    [Fact]
    public void Parse_accepts_a_store_folder_that_can_be_created()
    {
        //Arrange
        Dictionary<string, object> settings = Valid();
        settings["modelStore"] = _folder.Combine("new-store");

        //Act
        SpeechTestSettings read = Parse(settings);

        //Assert
        read.ModelStore.Should().Be(_folder.Combine("new-store"));
        Directory.Exists(read.ModelStore).Should().BeFalse();
    }

    /// <summary>Comments, trailing commas and a byte order mark are all fine in a file edited by hand.</summary>
    [Fact]
    public void Parse_allows_comments_trailing_commas_and_a_byte_order_mark()
    {
        //Arrange
        string json =
            "// a test of maya1\n" +
            "{\n" +
            "  \"model\": \"maya1\", /* the model */\n" +
            "  \"text\": \"Hello.\",\n" +
            "  \"voice\": \"A voice.\",\n" +
            "  \"allowDownload\": false,\n" +
            "  \"modelStore\": " + JsonSerializer.Serialize(_store) + ",\n" +
            "  \"output\": \"out.wav\",\n" +
            "  \"generation\": { \"temperature\": 0.5, },\n" +
            "}\n";
        byte[] bytes = Encoding.UTF8.GetPreamble();
        byte[] content = Encoding.UTF8.GetBytes(json);
        byte[] withMark = new byte[bytes.Length + content.Length];
        bytes.CopyTo(withMark, 0);
        content.CopyTo(withMark, bytes.Length);

        //Act
        SpeechTestSettings read = SettingsReader.Parse(withMark, _settingsPath);

        //Assert
        read.Model.Should().Be("maya1");
        read.Generation["temperature"].Should().Be(0.5);
    }

    /// <summary>A required key that is missing is reported, with what the key is for.</summary>
    [Theory]
    [MemberData(nameof(RequiredKeys))]
    public void Parse_reports_a_missing_required_key(string key)
    {
        //Arrange
        Dictionary<string, object> settings = Valid();
        settings.Remove(key);

        //Act
        SettingsException thrown = ParseFailure(settings);

        //Assert
        thrown.Problems.Should().ContainSingle();
        thrown.Problems[0].Should().StartWith("'" + key + "' is required");
    }

    /// <summary>A null for a required key is not a value.</summary>
    [Theory]
    [MemberData(nameof(RequiredKeys))]
    public void Parse_reports_null_for_a_required_key(string key)
    {
        //Arrange
        Dictionary<string, object> settings = Valid();
        settings[key] = null;

        //Act
        SettingsException thrown = ParseFailure(settings);

        //Assert
        thrown.Problems.Should().ContainSingle();
        thrown.Problems[0].Should().StartWith("'" + key + "' must be");
        thrown.Problems[0].Should().Contain("null");
    }

    /// <summary>A value of the wrong type is reported, naming the key and what it was given.</summary>
    [Theory]
    [InlineData("model", 1, "'model' must be a string, not a number")]
    [InlineData("text", true, "'text' must be a string, not true or false")]
    [InlineData("voice", 3.5, "'voice' must be a string, not a number")]
    [InlineData("language", 7, "'language' must be a string, not a number")]
    [InlineData("allowDownload", "true", "'allowDownload' must be true or false, not a string")]
    [InlineData("allowDownload", 1, "'allowDownload' must be true or false, not a number")]
    [InlineData("modelStore", false, "'modelStore' must be a string, not true or false")]
    [InlineData("output", 0, "'output' must be a string, not a number")]
    [InlineData("wavFormat", 16, "'wavFormat' must be a string, not a number")]
    [InlineData("seed", "1234", "'seed' must be a whole number from 0 to 4294967294, not a string")]
    public void Parse_reports_a_value_of_the_wrong_type(string key, object value, string expected)
    {
        //Arrange
        Dictionary<string, object> settings = Valid();
        settings[key] = value;

        //Act
        SettingsException thrown = ParseFailure(settings);

        //Assert
        thrown.Problems.Should().ContainSingle();
        thrown.Problems[0].Should().StartWith(expected);
    }

    /// <summary>A seed must be a whole number in range, and the reserved one is out of it.</summary>
    [Theory]
    [InlineData("1.5")]
    [InlineData("-1")]
    [InlineData("4294967295")]
    [InlineData("1e3")]
    [InlineData("99999999999")]
    public void Parse_reports_a_seed_that_is_not_a_whole_number_in_range(string seed)
    {
        //Arrange
        string json = Json(Valid()).Replace("\"seed\":1234", "\"seed\":" + seed);

        //Act
        SettingsException thrown = ParseTextFailure(json);

        //Assert
        thrown.Problems.Should().ContainSingle();
        thrown.Problems[0].Should().Be("'seed' must be a whole number from 0 to 4294967294; " + seed + " is not.");
    }

    /// <summary>"generation" is an object of names to numbers, and anything else is reported naming the entry.</summary>
    [Fact]
    public void Parse_reports_generation_overrides_that_are_not_numbers()
    {
        //Arrange
        Dictionary<string, object> settings = Valid();
        settings["generation"] = new Dictionary<string, object> { ["temperature"] = "hot", ["top_p"] = 0.9 };

        //Act
        SettingsException thrown = ParseFailure(settings);

        //Assert
        thrown.Problems.Should().ContainSingle();
        thrown.Problems[0].Should().Be("'generation.temperature' must be a number, not a string.");
    }

    /// <summary>"generation" that is not an object is reported.</summary>
    [Fact]
    public void Parse_reports_generation_that_is_not_an_object()
    {
        //Arrange
        Dictionary<string, object> settings = Valid();
        settings["generation"] = new[] { 1, 2 };

        //Act
        SettingsException thrown = ParseFailure(settings);

        //Assert
        thrown.Problems[0].Should().Be("'generation' must be an object of names to numbers, not an array.");
    }

    /// <summary>Text and a voice must say something.</summary>
    [Theory]
    [InlineData("text")]
    [InlineData("voice")]
    public void Parse_reports_empty_text_or_voice(string key)
    {
        //Arrange
        Dictionary<string, object> settings = Valid();
        settings[key] = "   ";

        //Act
        SettingsException thrown = ParseFailure(settings);

        //Assert
        thrown.Problems.Should().Equal("'" + key + "' must not be empty.");
    }

    /// <summary>A model name is matched exactly; the message lists the models.</summary>
    [Theory]
    [InlineData("Maya1")]
    [InlineData("maya")]
    [InlineData("qwen3-tts")]
    public void Parse_reports_a_model_that_is_not_in_the_catalogue(string model)
    {
        //Arrange
        Dictionary<string, object> settings = Valid();
        settings["model"] = model;

        //Act
        SettingsException thrown = ParseFailure(settings);

        //Assert
        thrown.Problems.Should().ContainSingle();
        thrown.Problems[0].Should().Contain("maya1, qwen3-tts-voicedesign, voxcpm2");
        thrown.Problems[0].Should().Contain("\"" + model + "\"");
        thrown.Problems[0].Should().Contain("case-sensitive");
    }

    /// <summary>The WAV format is "pcm16" or "float32", exactly.</summary>
    [Theory]
    [InlineData("PCM16")]
    [InlineData("pcm24")]
    [InlineData("float")]
    public void Parse_reports_a_wav_format_it_does_not_know(string format)
    {
        //Arrange
        Dictionary<string, object> settings = Valid();
        settings["wavFormat"] = format;

        //Act
        SettingsException thrown = ParseFailure(settings);

        //Assert
        thrown.Problems.Should().Equal(
            "'wavFormat' must be \"pcm16\" or \"float32\"; \"" + format + "\" is not (values are case-sensitive).");
    }

    /// <summary>A key in the wrong case is not the key, and the right spelling is suggested.</summary>
    [Theory]
    [InlineData("Model", "model")]
    [InlineData("allowdownload", "allowDownload")]
    [InlineData("ModelStore", "modelStore")]
    [InlineData("WAVFORMAT", "wavFormat")]
    public void Parse_reports_a_key_in_the_wrong_case_and_suggests_the_right_one(string written, string meant)
    {
        //Arrange
        Dictionary<string, object> settings = Valid();
        object value = settings.ContainsKey(meant) ? settings[meant] : "pcm16";
        settings.Remove(meant);
        settings[written] = value;

        //Act
        SettingsException thrown = ParseFailure(settings);

        //Assert
        thrown.Problems.Should().Contain(
            "'" + written + "' is not a setting; keys are case-sensitive - did you mean '" + meant + "'?");
    }

    /// <summary>A key the application does not know at all is reported, with the keys it does know.</summary>
    [Fact]
    public void Parse_reports_an_unknown_key_and_lists_the_settings()
    {
        //Arrange
        Dictionary<string, object> settings = Valid();
        settings["speed"] = 1.2;

        //Act
        SettingsException thrown = ParseFailure(settings);

        //Assert
        thrown.Problems.Should().ContainSingle();
        thrown.Problems[0].Should().Be(
            "'speed' is not a setting; the settings are model, text, voice, language, allowDownload, modelStore, "
                + "output, wavFormat, seed, generation.");
    }

    /// <summary>A key written twice is reported, once.</summary>
    [Fact]
    public void Parse_reports_a_key_written_twice()
    {
        //Arrange
        string json = Json(Valid()).Replace("\"seed\":1234", "\"seed\":1234,\"seed\":5,\"seed\":6");

        //Act
        SettingsException thrown = ParseTextFailure(json);

        //Assert
        thrown.Problems.Should().Equal("'seed' appears more than once.");
    }

    /// <summary>Every problem in a file is reported at once, so one run shows all that is wrong.</summary>
    [Fact]
    public void Parse_reports_every_problem_at_once()
    {
        //Arrange
        Dictionary<string, object> settings = Valid();
        settings.Remove("text");
        settings["model"] = "Maya1";
        settings["allowDownload"] = "yes";
        settings["colour"] = "blue";

        //Act
        SettingsException thrown = ParseFailure(settings);

        //Assert
        thrown.Problems.Should().HaveCount(4);
        thrown.Message.Should().Contain("4 problems");
        thrown.Message.Should().Contain("'colour'");
        thrown.Message.Should().Contain("'text' is required");
        thrown.Message.Should().Contain("'model' must be one of");
        thrown.Message.Should().Contain("'allowDownload' must be true or false");
    }

    /// <summary>Text that is not JSON is reported with a line and a column counted from one.</summary>
    [Fact]
    public void Parse_reports_text_that_is_not_json_with_its_line_and_column()
    {
        //Act
        SettingsException thrown = ParseTextFailure("{\n  \"model\": \"maya1\"\n  \"text\": \"x\"\n}");

        //Assert
        thrown.Problems.Should().ContainSingle();
        thrown.Problems[0].Should().StartWith("it is not valid JSON at line 3, column 3:");
    }

    /// <summary>The file must hold one object.</summary>
    [Fact]
    public void Parse_reports_a_file_that_is_not_an_object()
    {
        //Act
        SettingsException thrown = ParseTextFailure("[ \"maya1\" ]");

        //Assert
        thrown.Problems.Should().Equal("the file must hold one JSON object, { ... }, but it holds an array.");
    }

    /// <summary>The output must be a .wav file, and not a folder.</summary>
    [Fact]
    public void Parse_reports_an_output_that_is_not_a_wav_file_or_is_a_folder()
    {
        //Arrange
        Dictionary<string, object> notWave = Valid();
        notWave["output"] = "out.mp3";
        Dictionary<string, object> folder = Valid();
        Directory.CreateDirectory(_folder.Combine("config", "a-folder.wav"));
        folder["output"] = "a-folder.wav";

        //Act
        SettingsException first = ParseFailure(notWave);
        SettingsException second = ParseFailure(folder);

        //Assert
        first.Problems[0].Should().StartWith("'output' must name a .wav file;");
        second.Problems[0].Should().Contain("which is a folder, not a file");
    }

    /// <summary>
    /// A store folder that does not exist, in a folder that does not exist either, is refused - which is
    /// what keeps a store on an unmounted volume from being created on the boot drive instead.
    /// </summary>
    [Fact]
    public void Parse_reports_a_store_folder_whose_parent_does_not_exist()
    {
        //Arrange
        Dictionary<string, object> settings = Valid();
        settings["modelStore"] = _folder.Combine("not-mounted", "CodeBrix_Ollama_Models");

        //Act
        SettingsException thrown = ParseFailure(settings);

        //Assert
        thrown.Problems.Should().ContainSingle();
        thrown.Problems[0].Should().Contain("Is the volume mounted?");
        thrown.Problems[0].Should().StartWith("'modelStore'");
    }

    /// <summary>A store that is a file is refused.</summary>
    [Fact]
    public void Parse_reports_a_store_that_is_a_file()
    {
        //Arrange
        string file = _folder.Combine("a-file");
        File.WriteAllText(file, "x");
        Dictionary<string, object> settings = Valid();
        settings["modelStore"] = file;

        //Act
        SettingsException thrown = ParseFailure(settings);

        //Assert
        thrown.Problems[0].Should().Contain("which is a file, not a folder");
    }

    /// <summary>A leading "~" is not expanded, so it is refused rather than read as a folder called "~".</summary>
    [Theory]
    [InlineData("output", "~/out.wav")]
    [InlineData("modelStore", "~/models")]
    public void Parse_reports_a_path_that_starts_with_a_tilde(string key, string value)
    {
        //Arrange
        Dictionary<string, object> settings = Valid();
        settings[key] = value;

        //Act
        SettingsException thrown = ParseFailure(settings);

        //Assert
        thrown.Problems.Should().Equal(
            "'" + key + "' starts with '~', which is not expanded; write the whole path, or one relative to the settings file.");
    }

    /// <summary>A file that cannot be read is a settings problem that says why.</summary>
    [Fact]
    public void Read_reports_a_file_that_cannot_be_read()
    {
        //Act
        Action act = () => SettingsReader.Read(_folder.Combine("missing.json"));

        //Assert
        act.Should().Throw<SettingsException>().Which.Problems[0].Should().StartWith("the file could not be read:");
    }

    /// <summary>Read reads a file from disk and resolves against its folder.</summary>
    [Fact]
    public void Read_reads_a_file_from_disk()
    {
        //Arrange
        File.WriteAllText(_settingsPath, Json(Valid()));

        //Act
        SpeechTestSettings read = SettingsReader.Read(_settingsPath);

        //Assert
        read.OutputPath.Should().Be(_folder.Combine("config", "out.wav"));
    }

    /// <summary>The help text lists every key with whether it is required.</summary>
    [Fact]
    public void Keys_list_every_setting_with_whether_it_is_required()
    {
        //Assert
        SettingsReader.Keys.Should().HaveCount(10);
        foreach (SettingKey key in SettingsReader.Keys)
        {
            bool required = key.Name is "model" or "text" or "voice" or "allowDownload" or "modelStore" or "output";
            key.IsRequired.Should().Be(required);
            key.Description.Should().NotBeNullOrWhiteSpace();
        }
    }

    /// <summary>
    /// A valid set of settings, key by key.
    /// </summary>
    /// <returns>The settings.</returns>
    private Dictionary<string, object> Valid()
    {
        return new Dictionary<string, object>
        {
            ["model"] = "maya1",
            ["text"] = "Hello there.",
            ["voice"] = "A calm voice.",
            ["allowDownload"] = false,
            ["modelStore"] = _store,
            ["output"] = "out.wav"
        };
    }

    /// <summary>
    /// Settings as the compact JSON a file would hold, with a seed of 1234 at the end for the tests that
    /// edit the text.
    /// </summary>
    /// <param name="settings">The settings.</param>
    /// <returns>The JSON.</returns>
    private static string Json(Dictionary<string, object> settings)
    {
        var copy = new Dictionary<string, object>(settings) { ["seed"] = 1234 };
        return JsonSerializer.Serialize(copy);
    }

    /// <summary>Parses settings that must be valid.</summary>
    /// <param name="settings">The settings.</param>
    /// <returns>What was read.</returns>
    private SpeechTestSettings Parse(Dictionary<string, object> settings)
    {
        return SettingsReader.Parse(JsonSerializer.Serialize(settings), _settingsPath);
    }

    /// <summary>Parses settings that must be refused.</summary>
    /// <param name="settings">The settings.</param>
    /// <returns>The refusal.</returns>
    private SettingsException ParseFailure(Dictionary<string, object> settings)
    {
        return ParseTextFailure(JsonSerializer.Serialize(settings));
    }

    /// <summary>Parses text that must be refused.</summary>
    /// <param name="json">The text.</param>
    /// <returns>The refusal.</returns>
    private SettingsException ParseTextFailure(string json)
    {
        Action act = () => SettingsReader.Parse(json, _settingsPath);
        return act.Should().Throw<SettingsException>().Which;
    }
}
