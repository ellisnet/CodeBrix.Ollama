using System;
using System.Collections.Generic;
using System.Threading;
using System.Threading.Tasks;
using CodeBrix.Ollama.ModelRunner;
using SilverAssertions;
using Xunit;
using RunnerSpeechRequest = CodeBrix.Ollama.ModelRunner.SpeechRequest;
using RunnerSpeechResult = CodeBrix.Ollama.ModelRunner.SpeechResult;

namespace SpeechModelTester.ModelRunning.Tests;

/// <summary>
/// The loader every ISpeechModel shares, against a fake model: the application's request mapped onto
/// ModelRunner's, ModelRunner's result and statistics mapped back, and every failure turned into the failure
/// the application ends the run on.
/// </summary>
public class SpeechModelLoaderTests
{
    /// <summary>The loader hands the factory the files, and the synthesizer it returns carries the model's name.</summary>
    [Fact]
    public async Task LoadAsync_hands_the_factory_the_files()
    {
        //Arrange
        var model = new FakeSpeechModel();
        SpeechModelFiles handed = null;
        var loader = new SpeechModelLoader("maya1", (files, _) =>
        {
            handed = files;
            return Task.FromResult<ISpeechModel>(model);
        });
        SpeechModelFiles files = Files();

        //Act
        using ISpeechSynthesizer synthesizer = await loader.LoadAsync(files, TestContext.Current.CancellationToken);

        //Assert
        handed.Should().BeSameAs(files);
        synthesizer.ModelName.Should().Be("maya1");
        loader.PassesLanguage.Should().BeFalse();
    }

    /// <summary>
    /// The text, the voice as the voice description, the seed and the overrides reach ModelRunner; the
    /// language does not, for a model that does not take one.
    /// </summary>
    [Fact]
    public async Task SynthesizeAsync_maps_the_request_onto_ModelRunners()
    {
        //Arrange
        var model = new FakeSpeechModel();
        using ISpeechSynthesizer synthesizer = await LoadAsync(model);
        var request = new SpeechRequest(
            "Hello <laugh> there.",
            "A deep, calm voice.",
            "English",
            1234u,
            new Dictionary<string, double>
            {
                ["temperature"] = 0.7,
                ["top_p"] = 0.95,
                ["top_k"] = 40,
                ["repetition_penalty"] = 1.2,
                ["max_new_tokens"] = 1000,
                ["min_new_tokens"] = 7
            });

        //Act
        await synthesizer.SynthesizeAsync(request, TestContext.Current.CancellationToken);

        //Assert
        RunnerSpeechRequest handed = model.LastRequest;
        handed.Text.Should().Be("Hello <laugh> there.");
        handed.VoiceDescription.Should().Be("A deep, calm voice.");
        handed.Language.Should().BeNull();
        handed.Seed.Should().Be(1234u);
        handed.Options.Temperature.Should().Be(0.7f);
        handed.Options.TopP.Should().Be(0.95f);
        handed.Options.TopK.Should().Be(40);
        handed.Options.RepetitionPenalty.Should().Be(1.2f);
        handed.Options.MaxNewTokens.Should().Be(1000);
        handed.Options.MinNewTokens.Should().Be(7);
    }

    /// <summary>A model that takes a language is handed it; no overrides means the model's own settings.</summary>
    [Fact]
    public async Task SynthesizeAsync_passes_the_language_to_a_model_that_takes_one_and_no_options_for_no_overrides()
    {
        //Arrange
        var model = new FakeSpeechModel();
        using ISpeechSynthesizer synthesizer = await LoadAsync(model, passesLanguage: true);

        //Act
        await synthesizer.SynthesizeAsync(
            new SpeechRequest("Hello.", "A voice.", "en", 7u, null), TestContext.Current.CancellationToken);

        //Assert
        model.LastRequest.Language.Should().Be("en");
        model.LastRequest.Options.Should().BeNull();
    }

    /// <summary>
    /// The result says which language the model was handed: none for a model that takes none (whatever the settings
    /// file wrote), and the language as written for one that takes any.
    /// </summary>
    [Theory]
    [InlineData(false, null)]
    [InlineData(true, "French")]
    public async Task SynthesizeAsync_reports_the_language_the_model_was_handed(bool passesLanguage, string expected)
    {
        //Arrange
        var model = new FakeSpeechModel();
        using ISpeechSynthesizer synthesizer = await LoadAsync(model, passesLanguage);

        //Act
        SpeechResult result = await synthesizer.SynthesizeAsync(
            new SpeechRequest("Hello.", "A voice.", "French", 7u, null), TestContext.Current.CancellationToken);

        //Assert
        result.Language.Should().Be(expected);
        model.LastRequest.Language.Should().Be(expected);
    }

    /// <summary>
    /// A loader built with a language set needs one, and a loader built without one checks no language: Maya1
    /// is handed none whatever the settings file says, so it has nothing to refuse.
    /// </summary>
    [Fact]
    public void A_loader_without_a_language_set_checks_no_language()
    {
        //Arrange
        var loader = new SpeechModelLoader("maya1", (_, _) => Task.FromResult<ISpeechModel>(new FakeSpeechModel()));

        //Act
        Action check = () => loader.CheckRequest(new SpeechRequest("Hello.", "A voice.", "Klingon", 7u, null));
        Action noSet = () => new SpeechModelLoader(
            "qwen3-tts-voicedesign", (_, _) => Task.FromResult<ISpeechModel>(new FakeSpeechModel()), (SpeechLanguageSet)null);

        //Assert
        check.Should().NotThrow();
        noSet.Should().Throw<ArgumentNullException>();
    }

    /// <summary>
    /// A model's own check runs before anything is loaded, only once the overrides themselves are valid, and its
    /// problems are reported in the settings error with the others.
    /// </summary>
    [Fact]
    public void A_models_own_check_adds_its_problems_once_the_overrides_are_valid()
    {
        //Arrange
        int asked = 0;
        var loader = new SpeechModelLoader(
            "qwen3-tts-voicedesign",
            (_, _) => Task.FromResult<ISpeechModel>(new FakeSpeechModel()),
            Qwen3TtsSynthesizerFactory.Languages,
            (_, options) =>
            {
                asked++;
                return options?.TopK == 3 ? new[] { "'generation.top_k' 3 is too few", null } : null;
            });

        //Act
        Action refused = () => loader.CheckRequest(new SpeechRequest(
            "Hello.", "A voice.", "en", 7u, new Dictionary<string, double> { ["top_k"] = 3 }));
        Action invalid = () => loader.CheckRequest(new SpeechRequest(
            "Hello.", "A voice.", "en", 7u, new Dictionary<string, double> { ["top_k"] = 3.5 }));
        Action accepted = () => loader.CheckRequest(new SpeechRequest("Hello.", "A voice.", "en", 7u, null));

        //Assert
        refused.Should().Throw<SpeechRunningException>().Which.Message.Should().Be("'generation.top_k' 3 is too few.");
        invalid.Should().Throw<SpeechRunningException>().Which.Message.Should().Be("'generation.top_k' must be a whole number; 3.5 is not.");
        accepted.Should().NotThrow();
        asked.Should().Be(2);
    }

    /// <summary>ModelRunner's samples, rate, channels and every statistic come back; an ended run is whole.</summary>
    [Fact]
    public async Task SynthesizeAsync_maps_the_result_and_its_statistics_back()
    {
        //Arrange
        var model = new FakeSpeechModel();
        using ISpeechSynthesizer synthesizer = await LoadAsync(model);

        //Act
        SpeechResult result = await synthesizer.SynthesizeAsync(Request(), TestContext.Current.CancellationToken);

        //Assert
        result.Samples.Should().BeSameAs(model.Result.Samples);
        result.SampleRate.Should().Be(24_000);
        result.ChannelCount.Should().Be(1);
        SpeechGenerationStats stats = result.Stats;
        stats.PromptTokens.Should().Be(12);
        stats.GeneratedTokens.Should().Be(345);
        stats.AudioTokens.Should().Be(343);
        stats.DiscardedTokens.Should().Be(2);
        stats.CodecFrames.Should().Be(49);
        stats.PromptDuration.Should().Be(TimeSpan.FromSeconds(0.1));
        stats.GenerationDuration.Should().Be(TimeSpan.FromSeconds(3));
        stats.DecodeDuration.Should().Be(TimeSpan.FromSeconds(1.2));
        stats.TotalDuration.Should().Be(TimeSpan.FromSeconds(4.5));
        stats.TokensPerSecond.Should().Be(115d);
        stats.FinishReason.Should().Be("end of speech");
        stats.IsTruncated.Should().BeFalse();
    }

    /// <summary>The attempts a model threw away and ran again (VoxCPM2's retry_badcase) come back as Retries.</summary>
    [Fact]
    public async Task SynthesizeAsync_maps_the_retries_back()
    {
        //Arrange
        var model = new FakeSpeechModel
        {
            Result = new RunnerSpeechResult(new float[4], 48_000, 1, 1235u, FinishReason.Stop, new SpeechStatistics
            {
                PromptTokens = 21,
                GeneratedTokens = 160,
                AudioTokens = 30,
                DiscardedTokens = 130,
                Retries = 1,
                CodecFrames = 120
            })
        };
        using ISpeechSynthesizer synthesizer = await LoadAsync(model);

        //Act
        SpeechResult result = await synthesizer.SynthesizeAsync(Request(), TestContext.Current.CancellationToken);

        //Assert
        result.SampleRate.Should().Be(48_000);
        result.Stats.Retries.Should().Be(1);
        result.Stats.DiscardedTokens.Should().Be(130);
        result.Stats.AudioTokens.Should().Be(30);
    }

    /// <summary>A loader for a model that takes no language may still have a check of its own, but needs one.</summary>
    [Fact]
    public void A_loader_with_its_own_check_and_no_language_needs_the_check()
    {
        //Act
        Action act = () => new SpeechModelLoader(
            "voxcpm2",
            (_, _) => Task.FromResult<ISpeechModel>(new FakeSpeechModel()),
            (Func<SpeechRequest, SpeechGenerationOptions, IEnumerable<string>>)null);
        var loader = new SpeechModelLoader(
            "voxcpm2", (_, _) => Task.FromResult<ISpeechModel>(new FakeSpeechModel()), (_, _) => new[] { "no" });

        //Assert
        act.Should().Throw<ArgumentNullException>();
        loader.PassesLanguage.Should().BeFalse();
        loader.Languages.Should().BeNull();
        Action check = () => loader.CheckRequest(new SpeechRequest("Hello.", "A voice.", "Klingon", 7u, null));
        check.Should().Throw<SpeechRunningException>().Which.Message.Should().Be("no.");
    }

    /// <summary>Audio cut off by the token limit or a full context is truncated, and says which.</summary>
    [Theory]
    [InlineData(FinishReason.Length, "token limit reached (max_new_tokens)", true)]
    [InlineData(FinishReason.ContextFull, "context full", true)]
    [InlineData(FinishReason.Stop, "end of speech", false)]
    public async Task SynthesizeAsync_reports_a_truncated_result(FinishReason reason, string expected, bool truncated)
    {
        //Arrange
        var model = new FakeSpeechModel
        {
            Result = new RunnerSpeechResult(new float[4], 24_000, 1, 1234u, reason, null)
        };
        using ISpeechSynthesizer synthesizer = await LoadAsync(model);

        //Act
        SpeechResult result = await synthesizer.SynthesizeAsync(Request(), TestContext.Current.CancellationToken);

        //Assert
        result.Stats.FinishReason.Should().Be(expected);
        result.Stats.IsTruncated.Should().Be(truncated);
    }

    /// <summary>
    /// An override the model does not take is a settings error, caught before anything is loaded and again
    /// when generating, with a suggestion when only the spelling is off and the list of what there is.
    /// </summary>
    [Fact]
    public async Task An_unknown_override_is_a_settings_error_before_loading_and_when_generating()
    {
        //Arrange
        var model = new FakeSpeechModel();
        var loader = new SpeechModelLoader("maya1", (_, _) => Task.FromResult<ISpeechModel>(model));
        SpeechRequest request = Request(new Dictionary<string, double> { ["speed"] = 1.5 });

        //Act
        Action check = () => loader.CheckRequest(request);
        using ISpeechSynthesizer synthesizer = await loader.LoadAsync(Files(), TestContext.Current.CancellationToken);
        Func<Task> generate = () => synthesizer.SynthesizeAsync(request, TestContext.Current.CancellationToken);

        //Assert
        SpeechRunningException early = check.Should().Throw<SpeechRunningException>().Which;
        early.Failure.Should().Be(SpeechRunningFailure.InvalidSetting);
        early.Message.Should().Be(
            "maya1 does not take the generation override 'speed'; the overrides are temperature, top_p, top_k, "
            + "repetition_penalty, max_new_tokens, min_new_tokens.");
        (await generate.Should().ThrowAsync<SpeechRunningException>()).Which.Failure.Should().Be(SpeechRunningFailure.InvalidSetting);
        model.LastRequest.Should().BeNull();
    }

    /// <summary>Each bad value is named in the settings file's own words, and every problem is reported at once.</summary>
    [Theory]
    [InlineData("topP", 0.9, "did you mean 'top_p'?")]
    [InlineData("Temperature", 0.4, "did you mean 'temperature'?")]
    [InlineData("max-new-tokens", 100, "did you mean 'max_new_tokens'?")]
    [InlineData("top_k", 40.5, "'generation.top_k' must be a whole number; 40.5 is not.")]
    [InlineData("max_new_tokens", 0, "'generation.max_new_tokens' must be at least 1; 0 is not.")]
    [InlineData("min_new_tokens", -1, "'generation.min_new_tokens' must be at least 0; -1 is not.")]
    [InlineData("temperature", -0.1, "'generation.temperature' must be at least 0; -0.1 is not.")]
    [InlineData("top_p", 1.5, "'generation.top_p' must be above 0 and at most 1; 1.5 is not.")]
    [InlineData("top_p", 0, "'generation.top_p' must be above 0 and at most 1; 0 is not.")]
    [InlineData("repetition_penalty", 0, "'generation.repetition_penalty' must be above 0 (1 applies none); 0 is not.")]
    [InlineData("temperature", 1e300, "'generation.temperature' must be a finite number; 1E+300 is not.")]
    [InlineData("max_new_tokens", 1e12, "'generation.max_new_tokens' is out of range: 1000000000000.")]
    public void CheckRequest_names_each_bad_value(string key, double value, string expected)
    {
        //Arrange
        SpeechModelLoader loader = Maya1SynthesizerFactory.CreateLoader();

        //Act
        Action act = () => loader.CheckRequest(Request(new Dictionary<string, double> { [key] = value }));

        //Assert
        SpeechRunningException thrown = act.Should().Throw<SpeechRunningException>().Which;
        thrown.Failure.Should().Be(SpeechRunningFailure.InvalidSetting);
        thrown.Message.Should().Contain(expected);
    }

    /// <summary>Several problems are one message, and a minimum above the maximum is one of them.</summary>
    [Fact]
    public void CheckRequest_reports_every_problem_at_once()
    {
        //Arrange
        SpeechModelLoader loader = Maya1SynthesizerFactory.CreateLoader();
        var several = new Dictionary<string, double> { ["speed"] = 1, ["top_k"] = 0.5 };
        var crossed = new Dictionary<string, double> { ["max_new_tokens"] = 100, ["min_new_tokens"] = 200 };

        //Act
        Action actSeveral = () => loader.CheckRequest(Request(several));
        Action actCrossed = () => loader.CheckRequest(Request(crossed));

        //Assert
        string message = actSeveral.Should().Throw<SpeechRunningException>().Which.Message;
        message.Should().StartWith("the generation overrides are not valid for maya1: ");
        message.Should().Contain("'speed'");
        message.Should().Contain("'generation.top_k' must be a whole number");
        actCrossed.Should().Throw<SpeechRunningException>()
            .WithMessage("'generation.min_new_tokens' (200) must not be more than 'generation.max_new_tokens' (100).");
    }

    /// <summary>Valid overrides, whole numbers written as 40.0 included, pass the early check.</summary>
    [Fact]
    public void CheckRequest_accepts_valid_overrides()
    {
        //Arrange
        SpeechModelLoader loader = Maya1SynthesizerFactory.CreateLoader();
        var overrides = new Dictionary<string, double>
        {
            ["temperature"] = 0, ["top_p"] = 1, ["top_k"] = 40.0, ["repetition_penalty"] = 1,
            ["max_new_tokens"] = 2048, ["min_new_tokens"] = 28
        };

        //Act
        Action act = () => loader.CheckRequest(Request(overrides));

        //Assert
        act.Should().NotThrow();
    }

    /// <summary>A refusal by the model is a settings error, named in the settings file's words when it is about an override.</summary>
    [Fact]
    public async Task SynthesizeAsync_turns_the_models_refusals_into_settings_errors()
    {
        //Arrange
        var model = new FakeSpeechModel();
        using ISpeechSynthesizer synthesizer = await LoadAsync(model);

        //Act
        model.Failure = new ArgumentOutOfRangeException(nameof(SpeechGenerationOptions.MinNewTokens), 3000, "The minimum must be at most the maximum (2048).");
        SpeechRunningException range = await CatchAsync(synthesizer);
        model.Failure = new NotSupportedException("this model has no top-k");
        SpeechRunningException unsupported = await CatchAsync(synthesizer);
        model.Failure = new ArgumentException("The prompt needs a context of 5000; this model was loaded with 4096.", "request");
        SpeechRunningException tooLong = await CatchAsync(synthesizer);

        //Assert
        range.Failure.Should().Be(SpeechRunningFailure.InvalidSetting);
        range.Message.Should().StartWith("maya1 refused 'generation.min_new_tokens': The minimum must be at most the maximum (2048).");
        range.InnerException.Should().BeOfType<ArgumentOutOfRangeException>();
        unsupported.Failure.Should().Be(SpeechRunningFailure.InvalidSetting);
        unsupported.Message.Should().Be("maya1 cannot honour a generation override: this model has no top-k");
        tooLong.Failure.Should().Be(SpeechRunningFailure.InvalidSetting);
        tooLong.Message.Should().StartWith("maya1 refused the request: The prompt needs a context of 5000");
    }

    /// <summary>A model that fails while generating is a generation failure that keeps what it threw.</summary>
    [Fact]
    public async Task SynthesizeAsync_turns_an_inference_failure_into_a_generation_failure()
    {
        //Arrange
        var failure = new InferenceException("Maya1 produced no audio.");
        var model = new FakeSpeechModel { Failure = failure };
        using ISpeechSynthesizer synthesizer = await LoadAsync(model);

        //Act
        SpeechRunningException thrown = await CatchAsync(synthesizer);

        //Assert
        thrown.Failure.Should().Be(SpeechRunningFailure.GenerationFailed);
        thrown.Message.Should().Be("generating speech with maya1 failed: Maya1 produced no audio.");
        thrown.InnerException.Should().BeSameAs(failure);
    }

    /// <summary>Ctrl+C while generating travels out as a cancellation.</summary>
    [Fact]
    public async Task SynthesizeAsync_lets_a_cancellation_through()
    {
        //Arrange
        var model = new FakeSpeechModel();
        using ISpeechSynthesizer synthesizer = await LoadAsync(model);
        using var cancellation = new CancellationTokenSource();
        await cancellation.CancelAsync();

        //Act
        Func<Task> act = () => synthesizer.SynthesizeAsync(Request(), cancellation.Token);

        //Assert
        await act.Should().ThrowAsync<OperationCanceledException>();
    }

    /// <summary>
    /// A factory that cannot load is a load failure naming the model; one that finds a part missing says so
    /// itself; one that returns nothing is a load failure too.
    /// </summary>
    [Fact]
    public async Task LoadAsync_turns_a_failed_load_into_a_load_failure()
    {
        //Arrange
        var failure = new ModelLoadException("the GGUF is not Maya1: its vocabulary has 128,256 tokens");
        var failing = new SpeechModelLoader("maya1", (_, _) => Task.FromException<ISpeechModel>(failure));
        var missing = new SpeechModelLoader("maya1", (files, _) =>
        {
            files.RequireComponent(KnownSpeechModels.AudioCodecOnnxRole);
            return Task.FromResult<ISpeechModel>(null);
        });
        var empty = new SpeechModelLoader("maya1", (_, _) => Task.FromResult<ISpeechModel>(null));
        var noFiles = new SpeechModelFiles("maya1", Array.Empty<SpeechModelComponent>());

        //Act
        Func<Task> actFailing = () => failing.LoadAsync(noFiles, TestContext.Current.CancellationToken);
        Func<Task> actMissing = () => missing.LoadAsync(noFiles, TestContext.Current.CancellationToken);
        Func<Task> actEmpty = () => empty.LoadAsync(noFiles, TestContext.Current.CancellationToken);

        //Assert
        SpeechRunningException loadFailed = (await actFailing.Should().ThrowAsync<SpeechRunningException>()).Which;
        loadFailed.Failure.Should().Be(SpeechRunningFailure.LoadFailed);
        loadFailed.Message.Should().Be("maya1 could not be loaded: the GGUF is not Maya1: its vocabulary has 128,256 tokens");
        loadFailed.InnerException.Should().BeSameAs(failure);
        (await actMissing.Should().ThrowAsync<SpeechRunningException>()).Which.Failure.Should().Be(SpeechRunningFailure.MissingFiles);
        (await actEmpty.Should().ThrowAsync<SpeechRunningException>()).Which.Failure.Should().Be(SpeechRunningFailure.LoadFailed);
    }

    /// <summary>Disposing the synthesizer disposes the model once, and a disposed synthesizer generates nothing.</summary>
    [Fact]
    public async Task Dispose_releases_the_model_once()
    {
        //Arrange
        var model = new FakeSpeechModel();
        ISpeechSynthesizer synthesizer = await LoadAsync(model);

        //Act
        synthesizer.Dispose();
        synthesizer.Dispose();
        Func<Task> act = () => synthesizer.SynthesizeAsync(Request(), TestContext.Current.CancellationToken);

        //Assert
        model.Disposals.Should().Be(1);
        await act.Should().ThrowAsync<ObjectDisposedException>();
    }

    /// <summary>A loader needs a name and a factory.</summary>
    [Fact]
    public void Constructor_needs_a_name_and_a_factory()
    {
        //Act
        Action noName = () => new SpeechModelLoader(" ", (_, _) => Task.FromResult<ISpeechModel>(null));
        Action noFactory = () => new SpeechModelLoader("maya1", null);

        //Assert
        noName.Should().Throw<ArgumentException>();
        noFactory.Should().Throw<ArgumentNullException>();
    }

    /// <summary>Statistics refuse negative counts and durations, and a model with no timings says so.</summary>
    [Fact]
    public void Stats_refuse_negative_values_and_know_when_nothing_was_timed()
    {
        //Act
        Action frames = () => _ = new SpeechGenerationStats(0, 0, null) { CodecFrames = -1 };
        Action decode = () => _ = new SpeechGenerationStats(0, 0, null) { DecodeDuration = TimeSpan.FromSeconds(-1) };

        //Assert
        frames.Should().Throw<ArgumentOutOfRangeException>();
        decode.Should().Throw<ArgumentOutOfRangeException>();
        SpeechGenerationStats.None.HasTimings.Should().BeFalse();
        SpeechGenerationStats.None.TokensPerSecond.Should().Be(0d);
        new SpeechGenerationStats(0, 0, null) { DecodeDuration = TimeSpan.FromSeconds(1) }.HasTimings.Should().BeTrue();
    }

    private static async Task<ISpeechSynthesizer> LoadAsync(FakeSpeechModel model, bool passesLanguage = false)
    {
        var loader = new SpeechModelLoader("maya1", (_, _) => Task.FromResult<ISpeechModel>(model), passesLanguage);
        return await loader.LoadAsync(Files(), TestContext.Current.CancellationToken);
    }

    private static async Task<SpeechRunningException> CatchAsync(ISpeechSynthesizer synthesizer)
    {
        Func<Task> act = () => synthesizer.SynthesizeAsync(Request(), TestContext.Current.CancellationToken);
        return (await act.Should().ThrowAsync<SpeechRunningException>()).Which;
    }

    private static SpeechRequest Request(IReadOnlyDictionary<string, double> generation = null)
    {
        return new SpeechRequest("Hello.", "A warm voice.", null, 1234u, generation);
    }

    private static SpeechModelFiles Files()
    {
        return new SpeechModelFiles("maya1", new[]
        {
            new SpeechModelComponent(KnownSpeechModels.SpeechModelGgufRole, "hf.co/x/y:z-gguf", "gguf", "/nowhere/model.gguf", null)
        });
    }
}
