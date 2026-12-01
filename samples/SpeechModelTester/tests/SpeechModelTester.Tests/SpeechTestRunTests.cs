using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using SilverAssertions;
using SpeechModelTester.ModelManagement;
using SpeechModelTester.ModelRunning;
using Xunit;

namespace SpeechModelTester.Tests;

/// <summary>
/// A whole run of the application against fakes: every way it can end, the exit code each one ends with,
/// and what reaches standard output and standard error. Nothing is downloaded, converted or loaded.
/// </summary>
public class SpeechTestRunTests
{
    /// <summary>A run that goes all the way writes the WAV, prints the summary and ends with 0.</summary>
    [Fact]
    public async Task RunAsync_generates_writes_and_summarizes()
    {
        //Arrange
        using var harness = new RunHarness();
        string settingsPath = harness.WriteSettings(harness.ValidSettings());

        //Act
        int code = await harness.RunAsync(settingsPath);

        //Assert
        code.Should().Be(ExitCodes.Success);
        harness.Error.ToString().Should().BeEmpty();

        string expectedOutput = Path.Combine(harness.FolderPath, "output", "test.wav");
        harness.Writer.Writes.Should().HaveCount(1);
        harness.Writer.Writes[0].Path.Should().Be(expectedOutput);
        harness.Writer.Writes[0].Format.Should().Be(AudioSampleFormat.Pcm16);
        Directory.Exists(Path.GetDirectoryName(expectedOutput)).Should().BeTrue();

        harness.Workspaces.OpenedStores.Should().Equal(harness.StoreDirectory);
        harness.Workspaces.LastWorkspace.AllowDownload.Should().Be(false);
        harness.Workspaces.LastWorkspace.Disposed.Should().BeTrue();
        harness.Runner.SynthesizerDisposed.Should().BeTrue();

        string output = harness.Output.ToString();
        output.Should().Contain("[1/5] acquire");
        output.Should().Contain("[5/5] write");
        output.Should().Contain("summary");
        output.Should().Contain("maya-research/maya1 @ b1b9b38ca9decbfcfd6c98ea93dd502bfd0f9572");
        output.Should().Contain("hubertsiuzdak/snac_24khz @ d73ad176a12188fcf4f360ba3bf2c2fbbe8f58ec");
        output.Should().Contain("1234 (from the settings file)");
        output.Should().Contain("24,000 Hz");
        output.Should().Contain("2.00 s");
        output.Should().Contain("generate    3.00 s");
        output.Should().Contain("real-time factor  1.50");
        output.Should().Contain(expectedOutput);
        output.Should().Contain("  2.00 s of audio at 24,000 Hz; 345 tokens at 150.0 tokens/s, 49 codec frames; end of speech");
        output.Should().Contain("  tokens            345 generated (343 audio, 2 discarded), 12 prompt");
        output.Should().Contain("  codec frames      49");
        output.Should().Contain("  finished          end of speech");
        output.Should().Contain("         decode     0.50 s (0.25 x the audio duration)");
        output.Should().NotContain("WARNING");
        harness.Runner.Checks.Should().Be(1);
    }

    /// <summary>
    /// Audio cut off by the token limit still ends the run with 0 - the WAV is written - but says so twice:
    /// as soon as it is generated, and in the summary.
    /// </summary>
    [Fact]
    public async Task RunAsync_warns_when_the_audio_was_cut_off()
    {
        //Arrange
        using var harness = new RunHarness();
        harness.Runner.Stats = new SpeechGenerationStats(12, 2048, "token limit reached (max_new_tokens)") { IsTruncated = true };
        string settingsPath = harness.WriteSettings(harness.ValidSettings());

        //Act
        int code = await harness.RunAsync(settingsPath);

        //Assert
        code.Should().Be(ExitCodes.Success);
        string output = harness.Output.ToString();
        output.Should().Contain("  WARNING: the audio is TRUNCATED - generation stopped at a limit (token limit reached (max_new_tokens))");
        output.Should().Contain("  WARNING           the audio is TRUNCATED");
        harness.Writer.Writes.Should().HaveCount(1);
    }

    /// <summary>
    /// A generation override the model does not take is found before anything is opened, downloaded or
    /// loaded: the real Maya1 loader refuses it, the run ends with 2, and the store is never opened.
    /// </summary>
    [Fact]
    public async Task RunAsync_refuses_a_bad_override_before_opening_the_store()
    {
        //Arrange
        using var harness = new RunHarness();
        harness.Synthesizers = SpeechSynthesizerRegistry.CreateDefault();
        Dictionary<string, object> settings = harness.ValidSettings();
        settings["generation"] = new Dictionary<string, object> { ["topP"] = 0.9, ["temperature"] = -1 };
        string settingsPath = harness.WriteSettings(settings);

        //Act
        int code = await harness.RunAsync(settingsPath);

        //Assert
        code.Should().Be(ExitCodes.InvalidSettings);
        string error = harness.Error.ToString();
        error.Should().Contain("error: the generation overrides are not valid for maya1: ");
        error.Should().Contain("maya1 does not take the generation override 'topP' (did you mean 'top_p'?)");
        error.Should().Contain("'generation.temperature' must be at least 0; -1 is not");
        harness.Workspaces.OpenedStores.Should().BeEmpty();
    }

    /// <summary>
    /// With ModelRunner's own WAV writer in place, the run writes a real file of the size the summary
    /// states - and a second run of the same settings replaces it.
    /// </summary>
    [Theory]
    [InlineData("pcm16", 96_044L, "96.0 KB")]
    [InlineData("float32", 192_058L, "192 KB")]
    public async Task RunAsync_writes_a_real_wav_file_and_replaces_it_on_a_second_run(
        string wavFormat, long expectedBytes, string expectedSize)
    {
        //Arrange
        using var harness = new RunHarness();
        harness.AudioWriter = new WaveAudioFileWriter();
        Dictionary<string, object> settings = harness.ValidSettings();
        settings["wavFormat"] = wavFormat;
        string settingsPath = harness.WriteSettings(settings);
        string wav = Path.Combine(harness.FolderPath, "output", "test.wav");

        //Act
        int first = await harness.RunAsync(settingsPath);
        File.WriteAllBytes(wav, new byte[10]);
        int second = await harness.RunAsync(settingsPath);

        //Assert
        first.Should().Be(ExitCodes.Success);
        second.Should().Be(ExitCodes.Success);
        new FileInfo(wav).Length.Should().Be(expectedBytes);
        System.Text.Encoding.ASCII.GetString(File.ReadAllBytes(wav), 0, 4).Should().Be("RIFF");
        harness.Output.ToString().Should().Contain(wav + " (" + expectedSize + ")");
    }

    /// <summary>
    /// The application as shipped writes with ModelRunner's writer and loads all three models with the real
    /// loaders.
    /// </summary>
    [Fact]
    public void CreateDefault_wires_the_real_writer_and_the_real_loaders()
    {
        //Act
        SpeechTesterServices services = SpeechTesterServices.CreateDefault();

        //Assert
        services.AudioWriter.Should().BeOfType<WaveAudioFileWriter>();
        services.Synthesizers.Find("maya1").Should().BeOfType<SpeechModelLoader>();
        services.Synthesizers.Find("qwen3-tts-voicedesign").Should().BeOfType<SpeechModelLoader>()
            .Which.Languages.Should().BeSameAs(Qwen3TtsSynthesizerFactory.Languages);
        services.Synthesizers.Find("voxcpm2").Should().BeOfType<SpeechModelLoader>()
            .Which.PassesLanguage.Should().BeFalse();
    }

    /// <summary>
    /// The real Qwen3-TTS loader refuses a language it does not take, and frames its context cannot hold, before
    /// the store is opened - both in one message, and the run ends with 2.
    /// </summary>
    [Fact]
    public async Task RunAsync_refuses_a_qwen3_tts_language_and_frame_limit_before_opening_the_store()
    {
        //Arrange
        using var harness = new RunHarness();
        harness.Synthesizers = SpeechSynthesizerRegistry.CreateDefault();
        Dictionary<string, object> settings = harness.ValidSettings("qwen3-tts-voicedesign");
        settings["language"] = "Klingon";
        settings["generation"] = new Dictionary<string, object> { ["max_new_tokens"] = 8192 };
        string settingsPath = harness.WriteSettings(settings);

        //Act
        int code = await harness.RunAsync(settingsPath);

        //Assert
        code.Should().Be(ExitCodes.InvalidSettings);
        string error = harness.Error.ToString();
        error.Should().Contain("error: the settings are not valid for qwen3-tts-voicedesign: ");
        error.Should().Contain("'language' must be one qwen3-tts-voicedesign speaks - auto (the model decides), en (English)");
        error.Should().Contain("\"Klingon\" is not");
        error.Should().Contain("'generation.max_new_tokens' must be below 4,096");
        harness.Workspaces.OpenedStores.Should().BeEmpty();
    }

    /// <summary>
    /// The real Qwen3-TTS loader accepts the English name the model card uses: a run with "English" is not refused,
    /// and its summary says the model was handed "en".
    /// </summary>
    [Fact]
    public async Task RunAsync_accepts_an_english_language_name_for_qwen3_tts_and_reports_the_code()
    {
        //Arrange
        using var harness = new RunHarness();
        harness.Runner.LanguageUsed = "en";
        Dictionary<string, object> settings = harness.ValidSettings("qwen3-tts-voicedesign");
        settings["language"] = "English";
        string settingsPath = harness.WriteSettings(settings);
        SpeechModelLoader real = Qwen3TtsSynthesizerFactory.CreateLoader();

        //Act
        Action check = () => real.CheckRequest(new SpeechRequest("Hello.", "A voice.", "English", 1u, null));
        int code = await harness.RunAsync(settingsPath);

        //Assert
        check.Should().NotThrow();
        code.Should().Be(ExitCodes.Success);
        harness.Output.ToString().Should().Contain("  language          en (written \"English\")");
    }

    /// <summary>
    /// The converted Qwen3-TTS GGUF reaches the runner with its projector, and the load phase says it is a GGUF
    /// with one projector.
    /// </summary>
    [Fact]
    public async Task RunAsync_hands_the_runner_the_gguf_with_its_projector()
    {
        //Arrange
        using var harness = new RunHarness();
        string gguf = SpeechModelCatalog.Qwen3TtsVoiceDesignSpeechModel.StoreName + "-gguf";
        harness.Workspaces.Derived.Add(new PreparedComponent(
            ComponentRoles.SpeechModelGguf, gguf, "gguf", "/store/blobs/sha256-talker", null, true,
            new[] { "/store/blobs/sha256-projector" }));
        Dictionary<string, object> settings = harness.ValidSettings("qwen3-tts-voicedesign");
        settings["language"] = "en";
        string settingsPath = harness.WriteSettings(settings);

        //Act
        int code = await harness.RunAsync(settingsPath);

        //Assert
        code.Should().Be(ExitCodes.Success);
        SpeechModelComponent component = harness.Runner.LoadedFiles.RequireComponent(KnownSpeechModels.SpeechModelGgufRole);
        component.Name.Should().Be(gguf);
        component.ModelPath.Should().Be("/store/blobs/sha256-talker");
        component.ProjectorPaths.Should().Equal("/store/blobs/sha256-projector");
        string output = harness.Output.ToString();
        output.Should().Contain("  speech-model-gguf  " + gguf + " (GGUF + 1 projector)");
        output.Should().Contain("  speech-model  " + SpeechModelCatalog.Qwen3TtsVoiceDesignSpeechModel.StoreName + " (2 files)");
        output.Should().Contain("  language          en" + Environment.NewLine);
    }

    /// <summary>
    /// The real VoxCPM2 loader refuses the sampling overrides it has no use for before the store is opened, and
    /// the run ends with 2.
    /// </summary>
    [Fact]
    public async Task RunAsync_refuses_voxcpm2_sampling_overrides_before_opening_the_store()
    {
        //Arrange
        using var harness = new RunHarness();
        harness.Synthesizers = SpeechSynthesizerRegistry.CreateDefault();
        Dictionary<string, object> settings = harness.ValidSettings("voxcpm2");
        settings["generation"] = new Dictionary<string, object> { ["temperature"] = 0.7, ["max_new_tokens"] = 60 };
        string settingsPath = harness.WriteSettings(settings);

        //Act
        int code = await harness.RunAsync(settingsPath);

        //Assert
        code.Should().Be(ExitCodes.InvalidSettings);
        harness.Error.ToString().Should().Contain(
            "error: voxcpm2 does not take the generation override 'temperature': it samples no tokens");
        harness.Workspaces.OpenedStores.Should().BeEmpty();
    }

    /// <summary>
    /// A VoxCPM2 run goes all the way: its summary says what a token is for it (a patch) and how many attempts
    /// were retried, and the language it ignores is noted.
    /// </summary>
    [Fact]
    public async Task RunAsync_summarizes_a_voxcpm2_run_with_its_patches_and_retries()
    {
        //Arrange
        using var harness = new RunHarness();
        harness.Runner.SampleRate = 48_000;
        harness.Runner.Stats = new SpeechGenerationStats(21, 61, "end of speech")
        {
            AudioTokens = 31, DiscardedTokens = 30, Retries = 1, CodecFrames = 124
        };
        Dictionary<string, object> settings = harness.ValidSettings("voxcpm2");
        settings["language"] = "en";
        string settingsPath = harness.WriteSettings(settings);

        //Act
        int code = await harness.RunAsync(settingsPath);

        //Assert
        code.Should().Be(ExitCodes.Success);
        string output = harness.Output.ToString();
        output.Should().Contain("  token unit        one 0.16 s patch (4 latent frames of 40 ms)");
        output.Should().Contain("  retries           1 (an attempt the model never ended");
        output.Should().Contain("  2.00 s of audio at 48,000 Hz; 61 tokens");
        output.Should().Contain("  2.00 s of audio at 48,000 Hz; 61 tokens, 124 codec frames, 1 retry; end of speech");
        output.Should().Contain("\"language\" is used only by qwen3-tts-voicedesign; voxcpm2 ignores it.");
        harness.Runner.LastRequest.Language.Should().Be("en");
    }

    /// <summary>The runner is handed the request exactly as the settings file wrote it.</summary>
    [Fact]
    public async Task RunAsync_hands_the_runner_the_settings_and_the_resolved_files()
    {
        //Arrange
        using var harness = new RunHarness();
        Dictionary<string, object> settings = harness.ValidSettings("qwen3-tts-voicedesign");
        settings["language"] = "English";
        settings["wavFormat"] = "float32";
        settings["generation"] = new Dictionary<string, object> { ["temperature"] = 0.7 };
        string settingsPath = harness.WriteSettings(settings);

        //Act
        int code = await harness.RunAsync(settingsPath);

        //Assert
        code.Should().Be(ExitCodes.Success);
        SpeechRequest request = harness.Runner.LastRequest;
        request.Text.Should().Be("Welcome to the test. <laugh> This is working!");
        request.Voice.Should().Be("A warm, middle-aged female voice.");
        request.Language.Should().Be("English");
        request.Seed.Should().Be(1234u);
        request.Generation["temperature"].Should().Be(0.7);
        harness.Writer.Writes[0].Format.Should().Be(AudioSampleFormat.Float32);

        SpeechModelFiles files = harness.Runner.LoadedFiles;
        files.ModelName.Should().Be("qwen3-tts-voicedesign");
        SpeechModelComponent speech = files.RequireComponent(KnownSpeechModels.SpeechModelRole);
        speech.Name.Should().Be(SpeechModelCatalog.Qwen3TtsVoiceDesignSpeechModel.StoreName);
        speech.RequireFile("model.safetensors").Should()
            .Be(Path.Combine(harness.StoreDirectory, "blobs", "sha256-" + new string('2', 64)));
    }

    /// <summary>With no seed in the file, one is chosen, used, and printed so that the run can be repeated.</summary>
    [Fact]
    public async Task RunAsync_chooses_a_seed_and_prints_it_when_the_file_names_none()
    {
        //Arrange
        using var harness = new RunHarness();
        Dictionary<string, object> settings = harness.ValidSettings();
        settings.Remove("seed");
        string settingsPath = harness.WriteSettings(settings);

        //Act
        int code = await harness.RunAsync(settingsPath);

        //Assert
        code.Should().Be(ExitCodes.Success);
        harness.Runner.LastRequest.Seed.Should().Be(RunHarness.ChosenSeed);
        harness.Output.ToString().Should().Contain("seed         31337 (chosen at random)");
        harness.Output.ToString().Should().Contain("put \"seed\": 31337 in the settings file to repeat this run");
    }

    /// <summary>A language given to a model that does not take one is noted, not refused.</summary>
    [Fact]
    public async Task RunAsync_notes_a_language_the_model_ignores()
    {
        //Arrange
        using var harness = new RunHarness();
        Dictionary<string, object> settings = harness.ValidSettings("voxcpm2");
        settings["language"] = "French";
        string settingsPath = harness.WriteSettings(settings);

        //Act
        int code = await harness.RunAsync(settingsPath);

        //Assert
        code.Should().Be(ExitCodes.Success);
        harness.Output.ToString().Should().Contain("\"language\" is used only by qwen3-tts-voicedesign; voxcpm2 ignores it.");
    }

    /// <summary>--help prints the usage, the settings keys and the exit codes, and ends with 0.</summary>
    [Fact]
    public async Task RunAsync_prints_help()
    {
        //Arrange
        using var harness = new RunHarness();

        //Act
        int code = await harness.RunAsync("--help");

        //Assert
        code.Should().Be(ExitCodes.Success);
        string output = harness.Output.ToString();
        output.Should().Contain("USAGE");
        output.Should().Contain("allowDownload");
        output.Should().Contain("EXIT CODES");
        output.Should().Contain("130");
        output.Should().Contain("LANGUAGE (qwen3-tts-voicedesign only)");
        output.Should().Contain("auto (the model decides), en (English), de (German)");
        harness.Workspaces.OpenedStores.Should().BeEmpty();
    }

    /// <summary>Every usage error ends with 1, says what is wrong, and says how to get help.</summary>
    [Theory]
    [InlineData(new string[0], "no settings file was given")]
    [InlineData(new[] { "a.json", "b.json" }, "exactly one settings file")]
    [InlineData(new[] { "--quiet", "a.json" }, "'--quiet' is not an option")]
    public async Task RunAsync_ends_a_usage_error_with_1(string[] args, string expected)
    {
        //Arrange
        using var harness = new RunHarness();

        //Act
        int code = await harness.RunAsync(args);

        //Assert
        code.Should().Be(ExitCodes.Usage);
        harness.Error.ToString().Should().Contain("error: " + expected);
        harness.Error.ToString().Should().Contain("--help");
    }

    /// <summary>A settings file that does not exist, or is a folder, is a usage error.</summary>
    [Fact]
    public async Task RunAsync_ends_with_1_when_the_settings_file_does_not_exist_or_is_a_folder()
    {
        //Arrange
        using var harness = new RunHarness();
        string missing = Path.Combine(harness.FolderPath, "missing.json");

        //Act
        int missingCode = await harness.RunAsync(missing);
        int folderCode = await harness.RunAsync(harness.StoreDirectory);

        //Assert
        missingCode.Should().Be(ExitCodes.Usage);
        folderCode.Should().Be(ExitCodes.Usage);
        harness.Error.ToString().Should().Contain(missing + " does not exist");
        harness.Error.ToString().Should().Contain("is a folder, not a file");
    }

    /// <summary>A settings file that is not valid ends with 2 and lists every problem.</summary>
    [Fact]
    public async Task RunAsync_ends_invalid_settings_with_2()
    {
        //Arrange
        using var harness = new RunHarness();
        Dictionary<string, object> settings = harness.ValidSettings();
        settings["Model"] = settings["model"];
        settings.Remove("model");
        settings.Remove("voice");
        string settingsPath = harness.WriteSettings(settings);

        //Act
        int code = await harness.RunAsync(settingsPath);

        //Assert
        code.Should().Be(ExitCodes.InvalidSettings);
        string error = harness.Error.ToString();
        error.Should().Contain("error: the settings file " + settingsPath + " is not valid (3 problems)");
        error.Should().Contain("did you mean 'model'?");
        error.Should().Contain("'voice' is required");
        harness.Workspaces.OpenedStores.Should().BeEmpty();
    }

    /// <summary>Each failure of the store or the runner ends with its own exit code and prints its message.</summary>
    [Theory]
    [MemberData(nameof(FailureCases))]
    public async Task RunAsync_ends_each_failure_with_its_exit_code(string failure, int expectedCode, string expectedMessage)
    {
        //Arrange
        using var harness = new RunHarness();
        Arrange(harness, failure);
        string settingsPath = harness.WriteSettings(harness.ValidSettings());

        //Act
        int code = await harness.RunAsync(settingsPath);

        //Assert
        code.Should().Be(expectedCode);
        harness.Error.ToString().Should().Contain("error: " + expectedMessage);
        harness.Output.ToString().Should().NotContain("summary");
        harness.Error.ToString().Should().NotContain("   at ");
    }

    /// <summary>The failures, the exit code each ends with, and the start of its message.</summary>
    /// <returns>The cases.</returns>
    public static TheoryData<string, int, string> FailureCases()
    {
        return new TheoryData<string, int, string>
        {
            { "missing", ExitCodes.ModelMissing, "maya1 needs files that are not in the model store" },
            { "download", ExitCodes.DownloadFailed, "openbmb/VoxCPM2 could not be downloaded" },
            { "setup-pending", ExitCodes.NotImplemented, "setup for maya1 is not implemented yet" },
            { "setup-failed", ExitCodes.Unexpected, "setup for maya1 failed" },
            { "load-pending", ExitCodes.NotImplemented, "speech generation for maya1 is not implemented yet" },
            { "no-loader", ExitCodes.NotImplemented, "speech generation for maya1 is not implemented yet" },
            { "load-failed", ExitCodes.Unexpected, "maya1 could not be loaded: the GGUF is not Maya1" },
            { "write-failed", ExitCodes.Unexpected, "the WAV file /work/out.wav could not be written: disk full" },
            { "bad-override-early", ExitCodes.InvalidSettings, "maya1 does not take the generation override 'speed'" },
            { "bad-override", ExitCodes.InvalidSettings, "maya1 refused 'generation.min_new_tokens'" },
            { "generation-failed", ExitCodes.Unexpected, "the model stopped" },
            { "unexpected", ExitCodes.Unexpected, "unexpected InvalidOperationException: something odd" }
        };
    }

    /// <summary>An unexpected error prints its stack trace only when --verbose asks for it.</summary>
    [Fact]
    public async Task RunAsync_prints_the_stack_trace_of_an_unexpected_error_only_with_verbose()
    {
        //Arrange
        using var harness = new RunHarness();
        Arrange(harness, "unexpected");
        string settingsPath = harness.WriteSettings(harness.ValidSettings());

        //Act
        int quiet = await harness.RunAsync(settingsPath);
        string quietError = harness.Error.ToString();
        harness.Error.GetStringBuilder().Clear();
        int verbose = await harness.RunAsync("--verbose", settingsPath);
        string verboseError = harness.Error.ToString();

        //Assert
        quiet.Should().Be(ExitCodes.Unexpected);
        verbose.Should().Be(ExitCodes.Unexpected);
        quietError.Should().Contain("Run with --verbose for the stack trace.");
        quietError.Should().NotContain("System.InvalidOperationException: something odd");
        verboseError.Should().Contain("System.InvalidOperationException: something odd");
    }

    /// <summary>Ctrl+C ends the run cleanly with 130, and says that what was downloaded is kept.</summary>
    [Fact]
    public async Task RunAsync_ends_a_cancelled_run_with_130()
    {
        //Arrange
        using var harness = new RunHarness();
        string settingsPath = harness.WriteSettings(harness.ValidSettings());
        using var cancellation = new CancellationTokenSource();
        await cancellation.CancelAsync();

        //Act
        int code = await harness.RunAsync(cancellation.Token, settingsPath);

        //Assert
        code.Should().Be(ExitCodes.Cancelled);
        harness.Error.ToString().Should().Contain("error: cancelled.");
        harness.Workspaces.LastWorkspace.Disposed.Should().BeTrue();
    }

    /// <summary>A cancellation nobody asked for is not Ctrl+C: it is an unexpected error.</summary>
    [Fact]
    public async Task RunAsync_treats_a_cancellation_nobody_asked_for_as_unexpected()
    {
        //Arrange
        using var harness = new RunHarness();
        harness.Workspaces.AcquireFailure = new TaskCanceledException("timed out");
        string settingsPath = harness.WriteSettings(harness.ValidSettings());

        //Act
        int code = await harness.RunAsync(settingsPath);

        //Assert
        code.Should().Be(ExitCodes.Unexpected);
    }

    /// <summary>
    /// The real store, wired as the application wires it, against an empty folder with downloading not
    /// allowed: it ends with 3, names both of Maya1's repositories at their commits, and leaves the folder
    /// empty.
    /// </summary>
    [Fact]
    public async Task RunAsync_with_the_real_store_reports_what_is_missing_and_leaves_an_empty_store_empty()
    {
        //Arrange
        using var harness = new RunHarness();
        harness.WorkspaceFactory = new SpeechModelWorkspaceFactory();
        string settingsPath = harness.WriteSettings(harness.ValidSettings());

        //Act
        int code = await harness.RunAsync(settingsPath);

        //Assert
        code.Should().Be(ExitCodes.ModelMissing);
        string error = harness.Error.ToString();
        error.Should().Contain("maya-research/maya1 at commit b1b9b38ca9decbfcfd6c98ea93dd502bfd0f9572");
        error.Should().Contain("hubertsiuzdak/snac_24khz at commit d73ad176a12188fcf4f360ba3bf2c2fbbe8f58ec");
        error.Should().Contain("Set \"allowDownload\": true");
        Directory.EnumerateFileSystemEntries(harness.StoreDirectory).Should().BeEmpty();
    }

    /// <summary>
    /// Every model in the catalogue has a setup and a loader, and the role names agree on both sides of the
    /// seam between the two libraries.
    /// </summary>
    [Fact]
    public void Catalogue_setups_and_loaders_agree()
    {
        //Arrange
        IReadOnlyCollection<string> setups = ModelSetupRegistry.CreateDefault().ModelNames;
        IReadOnlyCollection<string> loaders = SpeechSynthesizerRegistry.CreateDefault().ModelNames;

        //Assert
        setups.OrderBy(name => name).Should().Equal(SpeechModelCatalog.Names.OrderBy(name => name));
        loaders.OrderBy(name => name).Should().Equal(SpeechModelCatalog.Names.OrderBy(name => name));
        KnownSpeechModels.Maya1.Should().Be(SpeechModelCatalog.Maya1Name);
        KnownSpeechModels.Qwen3TtsVoiceDesign.Should().Be(SpeechModelCatalog.Qwen3TtsVoiceDesignName);
        KnownSpeechModels.VoxCpm2.Should().Be(SpeechModelCatalog.VoxCpm2Name);
        KnownSpeechModels.SpeechModelRole.Should().Be(ComponentRoles.SpeechModel);
        KnownSpeechModels.AudioCodecRole.Should().Be(ComponentRoles.AudioCodec);
        KnownSpeechModels.SpeechModelGgufRole.Should().Be(ComponentRoles.SpeechModelGguf);
        KnownSpeechModels.SpeechModelOnnxRole.Should().Be(ComponentRoles.SpeechModelOnnx);
        KnownSpeechModels.AudioCodecOnnxRole.Should().Be(ComponentRoles.AudioCodecOnnx);
    }

    /// <summary>
    /// Sets the fakes up for one kind of failure.
    /// </summary>
    /// <param name="harness">The harness.</param>
    /// <param name="failure">The kind of failure.</param>
    private static void Arrange(RunHarness harness, string failure)
    {
        switch (failure)
        {
            case "missing":
                harness.Workspaces.AcquireFailure = new ModelManagementException(
                    "maya1 needs files that are not in the model store, and \"allowDownload\" is false.",
                    ModelManagementFailure.ModelMissing);
                break;
            case "download":
                harness.Workspaces.AcquireFailure = new ModelManagementException(
                    "openbmb/VoxCPM2 could not be downloaded: the Hub answered 503",
                    ModelManagementFailure.DownloadFailed,
                    new System.Net.Http.HttpRequestException("the Hub answered 503"));
                break;
            case "setup-pending":
                harness.Workspaces.PrepareFailure = new ModelManagementException(
                    "setup for maya1 is not implemented yet", ModelManagementFailure.SetupNotImplemented);
                break;
            case "setup-failed":
                harness.Workspaces.PrepareFailure = new ModelManagementException(
                    "setup for maya1 failed: not supported", ModelManagementFailure.SetupFailed);
                break;
            case "load-pending":
                harness.Synthesizers = new SpeechSynthesizerRegistry(new[] { new PendingSpeechSynthesizerLoader("maya1") });
                break;
            case "load-failed":
                harness.Runner.LoadFailure = new SpeechRunningException(
                    "maya1 could not be loaded: the GGUF is not Maya1", SpeechRunningFailure.LoadFailed);
                break;
            case "no-loader":
                harness.Synthesizers = new SpeechSynthesizerRegistry(Array.Empty<ISpeechSynthesizerLoader>());
                break;
            case "write-failed":
                harness.Writer.WriteFailure = new SpeechRunningException(
                    "the WAV file /work/out.wav could not be written: disk full", SpeechRunningFailure.WriteFailed);
                break;
            case "bad-override-early":
                harness.Runner.CheckFailure = new SpeechRunningException(
                    "maya1 does not take the generation override 'speed'", SpeechRunningFailure.InvalidSetting);
                break;
            case "bad-override":
                harness.Runner.GenerateFailure = new SpeechRunningException(
                    "maya1 refused 'generation.min_new_tokens': The minimum must be at most the maximum (2048).",
                    SpeechRunningFailure.InvalidSetting);
                break;
            case "generation-failed":
                harness.Runner.GenerateFailure = new SpeechRunningException(
                    "the model stopped", SpeechRunningFailure.GenerationFailed);
                break;
            case "unexpected":
                harness.Workspaces.AcquireFailure = new InvalidOperationException("something odd");
                break;
        }
    }
}
