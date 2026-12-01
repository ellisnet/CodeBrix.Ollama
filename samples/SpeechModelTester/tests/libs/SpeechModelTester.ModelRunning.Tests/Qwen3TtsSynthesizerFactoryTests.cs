using System;
using System.Collections.Generic;
using System.IO;
using System.Threading.Tasks;
using CodeBrix.Ollama.ModelRunner;
using SilverAssertions;
using Xunit;
using RunnerSpeechRequest = CodeBrix.Ollama.ModelRunner.SpeechRequest;

namespace SpeechModelTester.ModelRunning.Tests;

/// <summary>
/// Qwen3-TTS VoiceDesign's part: the converted GGUF's talker and projector go to ModelRunner, a missing part is
/// said before anything is opened, the language is checked and turned into a code, and what the model would refuse
/// while generating is refused before anything is downloaded. No model is loaded: the request mapping runs against
/// a fake ModelRunner ISpeechModel.
/// </summary>
public class Qwen3TtsSynthesizerFactoryTests
{
    private const string GgufName = "hf.co/Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign:5ecdb67327fd37bb2e042aab12ff7391903235d3-gguf";

    /// <summary>A Qwen3-TTS handed only the original checkpoint says which part it was not handed.</summary>
    [Fact]
    public async Task LoadAsync_needs_the_gguf_speech_model()
    {
        //Arrange
        var files = new SpeechModelFiles(KnownSpeechModels.Qwen3TtsVoiceDesign, new[]
        {
            new SpeechModelComponent(KnownSpeechModels.SpeechModelRole, "hf.co/Qwen/x:y", "pytorch", null, null)
        });

        //Act
        Func<Task> act = () => Qwen3TtsSynthesizerFactory.LoadAsync(files, TestContext.Current.CancellationToken);

        //Assert
        SpeechRunningException thrown = (await act.Should().ThrowAsync<SpeechRunningException>()).Which;
        thrown.Failure.Should().Be(SpeechRunningFailure.MissingFiles);
        thrown.Message.Should().Contain("qwen3-tts-voicedesign was handed no speech-model-gguf");
    }

    /// <summary>A "GGUF" part with no weights file is not a GGUF model.</summary>
    [Fact]
    public async Task LoadAsync_needs_the_talkers_weights_file()
    {
        //Arrange
        var files = Files(new SpeechModelComponent(
            KnownSpeechModels.SpeechModelGgufRole, GgufName, "gguf", null, null, new[] { "/nowhere/projector" }));

        //Act
        Func<Task> act = () => Qwen3TtsSynthesizerFactory.LoadAsync(files, TestContext.Current.CancellationToken);

        //Assert
        SpeechRunningException thrown = (await act.Should().ThrowAsync<SpeechRunningException>()).Which;
        thrown.Failure.Should().Be(SpeechRunningFailure.MissingFiles);
        thrown.Message.Should().Be(GgufName + " is not a GGUF model: the store gave no weights file for it.");
    }

    /// <summary>
    /// A GGUF with no projector is refused before anything is opened, with what it means and what to do: it was
    /// not made by ModelManager's Qwen3-TTS conversion, and deleting it lets the setup convert again.
    /// </summary>
    [Fact]
    public async Task LoadAsync_refuses_a_gguf_without_its_projector_and_says_how_to_repair_it()
    {
        //Arrange
        var files = Files(new SpeechModelComponent(
            KnownSpeechModels.SpeechModelGgufRole, GgufName, "gguf", "/nowhere/talker", null, Array.Empty<string>()));

        //Act
        Func<Task> act = () => Qwen3TtsSynthesizerFactory.LoadAsync(files, TestContext.Current.CancellationToken);

        //Assert
        SpeechRunningException thrown = (await act.Should().ThrowAsync<SpeechRunningException>()).Which;
        thrown.Failure.Should().Be(SpeechRunningFailure.MissingFiles);
        thrown.Message.Should().StartWith(GgufName + " has no projector. Qwen3-TTS is two files");
        thrown.Message.Should().Contain("Delete " + GgufName + " from the model store and run again");
    }

    /// <summary>
    /// Files that are not on disk reach ModelRunner, which refuses them (it looks for the projector before it maps
    /// the talker, so no native engine is started), and the loader reports a load failure naming the model.
    /// </summary>
    [Fact]
    public async Task Loader_reports_files_that_are_not_there_as_a_load_failure()
    {
        //Arrange
        string nowhere = Path.Combine(Path.GetTempPath(), "SpeechModelTester-missing-" + Guid.NewGuid().ToString("N"));
        var files = Files(new SpeechModelComponent(
            KnownSpeechModels.SpeechModelGgufRole,
            GgufName,
            "gguf",
            Path.Combine(nowhere, "talker"),
            null,
            new[] { Path.Combine(nowhere, "projector") }));

        //Act
        Func<Task> act = () => Qwen3TtsSynthesizerFactory.CreateLoader().LoadAsync(files, TestContext.Current.CancellationToken);

        //Assert
        SpeechRunningException thrown = (await act.Should().ThrowAsync<SpeechRunningException>()).Which;
        thrown.Failure.Should().Be(SpeechRunningFailure.LoadFailed);
        thrown.Message.Should().StartWith("qwen3-tts-voicedesign could not be loaded: ");
        thrown.Message.Should().Contain("projector");
        Directory.Exists(nowhere).Should().BeFalse();
    }

    /// <summary>A loaded model that takes no voice description (a Base checkpoint) is refused and disposed.</summary>
    [Fact]
    public async Task RequireVoiceDesignAsync_refuses_and_disposes_a_model_that_takes_no_description()
    {
        //Arrange
        var baseModel = new FakeSpeechModel
        {
            Metadata = new SpeechModelMetadata("qwen3-tts", 24_000, 1, false, new[] { "en" }, Array.Empty<string>())
        };
        var designModel = new FakeSpeechModel
        {
            Metadata = new SpeechModelMetadata("qwen3-tts", 24_000, 1, true, new[] { "en" }, Array.Empty<string>())
        };

        //Act
        Func<Task> refuse = () => Qwen3TtsSynthesizerFactory.RequireVoiceDesignAsync(baseModel, GgufName);
        ISpeechModel kept = await Qwen3TtsSynthesizerFactory.RequireVoiceDesignAsync(designModel, GgufName);

        //Assert
        SpeechRunningException thrown = (await refuse.Should().ThrowAsync<SpeechRunningException>()).Which;
        thrown.Failure.Should().Be(SpeechRunningFailure.LoadFailed);
        thrown.Message.Should().Contain("takes no voice description (a Base checkpoint, not VoiceDesign)");
        baseModel.Disposals.Should().Be(1);
        kept.Should().BeSameAs(designModel);
        designModel.Disposals.Should().Be(0);
    }

    /// <summary>
    /// The ten languages of the 1.7B checkpoints, in the order of their codec tokens - the order ModelRunner lists
    /// them in - each with the English name Qwen's own examples use.
    /// </summary>
    [Fact]
    public void Languages_are_the_ten_of_the_checkpoint_in_codec_order()
    {
        //Act
        SpeechLanguageSet languages = Qwen3TtsSynthesizerFactory.Languages;

        //Assert
        languages.ModelName.Should().Be(KnownSpeechModels.Qwen3TtsVoiceDesign);
        languages.Codes.Should().Equal("en", "de", "es", "zh", "ja", "fr", "ko", "ru", "it", "pt");
        languages.NameOf("zh").Should().Be("Chinese");
        languages.NameOf("EN").Should().Be("English");
        languages.NameOf("nl").Should().BeNull();
        languages.Describe().Should().Be(
            "auto (the model decides), en (English), de (German), es (Spanish), zh (Chinese), ja (Japanese), "
            + "fr (French), ko (Korean), ru (Russian), it (Italian), pt (Portuguese)");
    }

    /// <summary>
    /// "auto", a code, a code with a region or script, and an English name are all accepted, in any case, and each
    /// becomes the code (or "auto") ModelRunner is handed; none at all stays none.
    /// </summary>
    [Theory]
    [InlineData("en", "en")]
    [InlineData("EN", "en")]
    [InlineData(" en ", "en")]
    [InlineData("en-US", "en")]
    [InlineData("en_GB", "en")]
    [InlineData("English", "en")]
    [InlineData("english", "en")]
    [InlineData("ENGLISH", "en")]
    [InlineData("Chinese", "zh")]
    [InlineData("zh-Hans", "zh")]
    [InlineData("pt-BR", "pt")]
    [InlineData("Portuguese", "pt")]
    [InlineData("auto", "auto")]
    [InlineData("Auto", "auto")]
    [InlineData(null, null)]
    public void Languages_accept_codes_regions_names_and_auto(string written, string expected)
    {
        //Act
        bool accepted = Qwen3TtsSynthesizerFactory.Languages.TryResolve(written, out string resolved);

        //Assert
        accepted.Should().BeTrue();
        resolved.Should().Be(expected);
        Qwen3TtsSynthesizerFactory.Languages.Resolve(written).Should().Be(expected);
    }

    /// <summary>A language the model does not take - or a misspelt one - is refused, as a settings error.</summary>
    [Theory]
    [InlineData("Klingon")]
    [InlineData("Englsh")]
    [InlineData("nl")]
    [InlineData("Dutch")]
    [InlineData("e")]
    [InlineData("English-US")]
    [InlineData("   ")]
    public void Languages_refuse_a_language_the_model_does_not_take(string written)
    {
        //Act
        bool accepted = Qwen3TtsSynthesizerFactory.Languages.TryResolve(written, out string resolved);
        Action act = () => Qwen3TtsSynthesizerFactory.Languages.Resolve(written);

        //Assert
        accepted.Should().BeFalse();
        resolved.Should().BeNull();
        SpeechRunningException thrown = act.Should().Throw<SpeechRunningException>().Which;
        thrown.Failure.Should().Be(SpeechRunningFailure.InvalidSetting);
        thrown.Message.Should().Be("'language' must be one qwen3-tts-voicedesign speaks - "
            + Qwen3TtsSynthesizerFactory.Languages.Describe() + ", written as the code or the English name - and \""
            + written + "\" is not.");
    }

    /// <summary>
    /// The shipped loader passes the language through its language set, and checks it before anything is
    /// downloaded: a language the model does not list is a settings error (exit code 2) that lists them all.
    /// </summary>
    [Fact]
    public void CheckRequest_refuses_a_language_the_model_does_not_list()
    {
        //Arrange
        SpeechModelLoader loader = Qwen3TtsSynthesizerFactory.CreateLoader();

        //Act
        Action act = () => loader.CheckRequest(Request("Klingon"));
        Action english = () => loader.CheckRequest(Request("English"));
        Action none = () => loader.CheckRequest(Request(null));

        //Assert
        loader.PassesLanguage.Should().BeTrue();
        loader.Languages.Should().BeSameAs(Qwen3TtsSynthesizerFactory.Languages);
        SpeechRunningException thrown = act.Should().Throw<SpeechRunningException>().Which;
        thrown.Failure.Should().Be(SpeechRunningFailure.InvalidSetting);
        thrown.Message.Should().StartWith("'language' must be one qwen3-tts-voicedesign speaks - auto (the model decides), en (English)");
        thrown.Message.Should().EndWith("and \"Klingon\" is not.");
        english.Should().NotThrow();
        none.Should().NotThrow();
    }

    /// <summary>
    /// All six overrides apply to Qwen3-TTS's talker; a name that is not one of them - the code predictor's
    /// settings included, which are fixed at load - is refused by name, before anything is downloaded.
    /// </summary>
    [Fact]
    public void CheckRequest_takes_the_six_overrides_and_refuses_any_other_name()
    {
        //Arrange
        SpeechModelLoader loader = Qwen3TtsSynthesizerFactory.CreateLoader();
        var all = new Dictionary<string, double>
        {
            ["temperature"] = 0.7,
            ["top_p"] = 0.95,
            ["top_k"] = 40,
            ["repetition_penalty"] = 1.1,
            ["max_new_tokens"] = 1000,
            ["min_new_tokens"] = 4
        };
        var subtalker = new Dictionary<string, double> { ["subtalker_temperature"] = 0.5 };

        //Act
        Action six = () => loader.CheckRequest(Request("en", all));
        Action other = () => loader.CheckRequest(Request("en", subtalker));

        //Assert
        six.Should().NotThrow();
        SpeechRunningException thrown = other.Should().Throw<SpeechRunningException>().Which;
        thrown.Failure.Should().Be(SpeechRunningFailure.InvalidSetting);
        thrown.Message.Should().Be("qwen3-tts-voicedesign does not take the generation override 'subtalker_temperature'; "
            + "the overrides are temperature, top_p, top_k, repetition_penalty, max_new_tokens, min_new_tokens.");
    }

    /// <summary>
    /// Frames that cannot fit the 4,096-position context beside a prompt, and a minimum above the default maximum,
    /// are refused before anything is downloaded rather than after the model has loaded.
    /// </summary>
    [Theory]
    [InlineData(8192d, null, "'generation.max_new_tokens' must be below 4,096 for qwen3-tts-voicedesign")]
    [InlineData(4096d, null, "'generation.max_new_tokens' must be below 4,096")]
    [InlineData(null, 3000d, "'generation.min_new_tokens' (3000) must not be more than qwen3-tts-voicedesign's default max_new_tokens (2048)")]
    public void CheckRequest_refuses_frames_the_context_cannot_hold(double? maximum, double? minimum, string expected)
    {
        //Arrange
        var overrides = new Dictionary<string, double>();
        if (maximum.HasValue)
        {
            overrides["max_new_tokens"] = maximum.Value;
        }
        if (minimum.HasValue)
        {
            overrides["min_new_tokens"] = minimum.Value;
        }

        //Act
        Action act = () => Qwen3TtsSynthesizerFactory.CreateLoader().CheckRequest(Request("en", overrides));

        //Assert
        SpeechRunningException thrown = act.Should().Throw<SpeechRunningException>().Which;
        thrown.Failure.Should().Be(SpeechRunningFailure.InvalidSetting);
        thrown.Message.Should().StartWith(expected);
    }

    /// <summary>A long but possible request - 4,000 frames, a minimum under the maximum it raises - is accepted.</summary>
    [Fact]
    public void CheckRequest_accepts_frames_the_context_can_hold()
    {
        //Arrange
        var overrides = new Dictionary<string, double> { ["max_new_tokens"] = 4000, ["min_new_tokens"] = 3000 };

        //Act
        Action act = () => Qwen3TtsSynthesizerFactory.CreateLoader().CheckRequest(Request("auto", overrides));

        //Assert
        act.Should().NotThrow();
        Qwen3TtsSynthesizerFactory.ContextSize.Should().Be(4096);
    }

    /// <summary>A language problem and an override problem are reported together, in one message.</summary>
    [Fact]
    public void CheckRequest_reports_every_problem_at_once()
    {
        //Arrange
        var overrides = new Dictionary<string, double> { ["topP"] = 0.9 };

        //Act
        Action act = () => Qwen3TtsSynthesizerFactory.CreateLoader().CheckRequest(Request("Klingon", overrides));

        //Assert
        string message = act.Should().Throw<SpeechRunningException>().Which.Message;
        message.Should().StartWith("the settings are not valid for qwen3-tts-voicedesign: ");
        message.Should().Contain("qwen3-tts-voicedesign does not take the generation override 'topP' (did you mean 'top_p'?)");
        message.Should().Contain("\"Klingon\" is not");
    }

    /// <summary>
    /// The request reaches ModelRunner as Qwen3-TTS takes it: "English" as "en", the voice as the voice description,
    /// the seed, and the overrides; the result says which language the model was handed.
    /// </summary>
    [Fact]
    public async Task SynthesizeAsync_hands_ModelRunner_the_code_for_an_english_name()
    {
        //Arrange
        var model = new FakeSpeechModel();
        using ISpeechSynthesizer synthesizer = await Loader(model).LoadAsync(Files(), TestContext.Current.CancellationToken);
        var request = new SpeechRequest(
            "Hello there.", "A warm, friendly young woman.", "English", 1234u,
            new Dictionary<string, double> { ["temperature"] = 0.8, ["max_new_tokens"] = 600 });

        //Act
        SpeechResult result = await synthesizer.SynthesizeAsync(request, TestContext.Current.CancellationToken);

        //Assert
        RunnerSpeechRequest handed = model.LastRequest;
        handed.Text.Should().Be("Hello there.");
        handed.VoiceDescription.Should().Be("A warm, friendly young woman.");
        handed.Language.Should().Be("en");
        handed.Seed.Should().Be(1234u);
        handed.Options.Temperature.Should().Be(0.8f);
        handed.Options.MaxNewTokens.Should().Be(600);
        handed.Options.TopP.Should().BeNull();
        result.Language.Should().Be("en");
    }

    /// <summary>"auto" is handed on as "auto", and no language as none: both leave the language to the model.</summary>
    [Theory]
    [InlineData("AUTO", "auto")]
    [InlineData(null, null)]
    public async Task SynthesizeAsync_leaves_the_language_to_the_model_for_auto_or_none(string written, string expected)
    {
        //Arrange
        var model = new FakeSpeechModel();
        using ISpeechSynthesizer synthesizer = await Loader(model).LoadAsync(Files(), TestContext.Current.CancellationToken);

        //Act
        SpeechResult result = await synthesizer.SynthesizeAsync(Request(written), TestContext.Current.CancellationToken);

        //Assert
        model.LastRequest.Language.Should().Be(expected);
        result.Language.Should().Be(expected);
    }

    /// <summary>A language the model does not take is refused at generation too, before the model is asked.</summary>
    [Fact]
    public async Task SynthesizeAsync_refuses_a_language_the_model_does_not_take()
    {
        //Arrange
        var model = new FakeSpeechModel();
        using ISpeechSynthesizer synthesizer = await Loader(model).LoadAsync(Files(), TestContext.Current.CancellationToken);

        //Act
        Func<Task> act = () => synthesizer.SynthesizeAsync(Request("Klingon"), TestContext.Current.CancellationToken);

        //Assert
        (await act.Should().ThrowAsync<SpeechRunningException>())
            .Which.Failure.Should().Be(SpeechRunningFailure.InvalidSetting);
        model.LastRequest.Should().BeNull();
    }

    /// <summary>
    /// ModelRunner's own refusal of a language - its metadata lists fewer than this factory does - is a settings
    /// error too.
    /// </summary>
    [Fact]
    public async Task SynthesizeAsync_reports_ModelRunners_refusal_of_a_language_as_a_settings_error()
    {
        //Arrange
        var model = new FakeSpeechModel
        {
            Failure = new ArgumentException("The qwen3-tts speech model does not speak 'ko'.", "Language")
        };
        using ISpeechSynthesizer synthesizer = await Loader(model).LoadAsync(Files(), TestContext.Current.CancellationToken);

        //Act
        Func<Task> act = () => synthesizer.SynthesizeAsync(Request("Korean"), TestContext.Current.CancellationToken);

        //Assert
        SpeechRunningException thrown = (await act.Should().ThrowAsync<SpeechRunningException>()).Which;
        thrown.Failure.Should().Be(SpeechRunningFailure.InvalidSetting);
        thrown.Message.Should().StartWith("qwen3-tts-voicedesign refused the request: ");
        model.LastRequest.Language.Should().Be("ko");
    }

    private static SpeechModelLoader Loader(FakeSpeechModel model)
    {
        return new SpeechModelLoader(
            KnownSpeechModels.Qwen3TtsVoiceDesign,
            (_, _) => Task.FromResult<ISpeechModel>(model),
            Qwen3TtsSynthesizerFactory.Languages);
    }

    private static SpeechRequest Request(string language, IReadOnlyDictionary<string, double> generation = null)
    {
        return new SpeechRequest("Hello.", "A warm voice.", language, 7u, generation);
    }

    private static SpeechModelFiles Files(params SpeechModelComponent[] components)
    {
        return new SpeechModelFiles(KnownSpeechModels.Qwen3TtsVoiceDesign, components);
    }
}
