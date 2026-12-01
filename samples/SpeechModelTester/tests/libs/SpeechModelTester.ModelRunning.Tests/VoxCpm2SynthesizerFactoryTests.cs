using System;
using System.Collections.Generic;
using System.IO;
using System.Threading.Tasks;
using CodeBrix.Ollama.ModelRunner;
using SilverAssertions;
using Xunit;
using RunnerSpeechRequest = CodeBrix.Ollama.ModelRunner.SpeechRequest;
using RunnerSpeechResult = CodeBrix.Ollama.ModelRunner.SpeechResult;

namespace SpeechModelTester.ModelRunning.Tests;

/// <summary>
/// VoxCPM2's part: the exported bundle's files all go to ModelRunner, a missing part is said before anything is
/// opened, the sampling overrides it has no use for are refused before anything is downloaded, and the language is
/// not handed on. No model is loaded: the request mapping runs against a fake ModelRunner ISpeechModel.
/// </summary>
public class VoxCpm2SynthesizerFactoryTests
{
    private const string OnnxName = "hf.co/openbmb/VoxCPM2:7936080b41163874f38610f46f438e2c0757f9fd-onnx";

    /// <summary>A VoxCPM2 handed only the original checkpoint says which part it was not handed.</summary>
    [Fact]
    public async Task LoadAsync_needs_the_onnx_bundle()
    {
        //Arrange
        var files = new SpeechModelFiles(KnownSpeechModels.VoxCpm2, new[]
        {
            new SpeechModelComponent(KnownSpeechModels.SpeechModelRole, "hf.co/openbmb/VoxCPM2:x", "pytorch", null, null)
        });

        //Act
        Func<Task> act = () => VoxCpm2SynthesizerFactory.LoadAsync(files, TestContext.Current.CancellationToken);

        //Assert
        SpeechRunningException thrown = (await act.Should().ThrowAsync<SpeechRunningException>()).Which;
        thrown.Failure.Should().Be(SpeechRunningFailure.MissingFiles);
        thrown.Message.Should().Contain("voxcpm2 was handed no speech-model-onnx");
    }

    /// <summary>The bundle must hold the descriptor every other file is found through.</summary>
    [Fact]
    public async Task LoadAsync_needs_the_descriptor()
    {
        //Arrange
        var files = Files(Bundle("/nowhere", "voxcpm2_base_lm.onnx", "tokenizer.json"));

        //Act
        Func<Task> act = () => VoxCpm2SynthesizerFactory.LoadAsync(files, TestContext.Current.CancellationToken);

        //Assert
        SpeechRunningException thrown = (await act.Should().ThrowAsync<SpeechRunningException>()).Which;
        thrown.Failure.Should().Be(SpeechRunningFailure.MissingFiles);
        thrown.Message.Should().Be(OnnxName + " has no file called voxcpm2.json.");
    }

    /// <summary>
    /// Files that are not on disk reach ModelRunner, which refuses them, and the loader reports a load failure
    /// naming the model.
    /// </summary>
    [Fact]
    public async Task Loader_reports_files_that_are_not_there_as_a_load_failure()
    {
        //Arrange
        string nowhere = Path.Combine(Path.GetTempPath(), "SpeechModelTester-missing-" + Guid.NewGuid().ToString("N"));
        var files = Files(Bundle(nowhere, "voxcpm2.json", "voxcpm2_base_lm.onnx", "tokenizer.json"));

        //Act
        Func<Task> act = () => VoxCpm2SynthesizerFactory.CreateLoader().LoadAsync(files, TestContext.Current.CancellationToken);

        //Assert
        SpeechRunningException thrown = (await act.Should().ThrowAsync<SpeechRunningException>()).Which;
        thrown.Failure.Should().Be(SpeechRunningFailure.LoadFailed);
        thrown.Message.Should().StartWith("voxcpm2 could not be loaded: ");
        Directory.Exists(nowhere).Should().BeFalse();
    }

    /// <summary>
    /// The shipped loader takes no language, and has a check of its own: the patch limits are taken, the four
    /// sampling overrides are refused by name - every one of them in one problem - with why and what applies.
    /// </summary>
    [Fact]
    public void CheckRequest_takes_the_patch_limits_and_refuses_the_sampling_overrides()
    {
        //Arrange
        SpeechModelLoader loader = VoxCpm2SynthesizerFactory.CreateLoader();
        var limits = new Dictionary<string, double> { ["max_new_tokens"] = 40, ["min_new_tokens"] = 6 };
        var sampling = new Dictionary<string, double>
        {
            ["temperature"] = 0.7, ["top_p"] = 0.9, ["top_k"] = 40, ["repetition_penalty"] = 1.1
        };
        var one = new Dictionary<string, double> { ["temperature"] = 0.7 };

        //Act
        Action taken = () => loader.CheckRequest(Request(limits));
        Action refused = () => loader.CheckRequest(Request(sampling));
        Action refusedOne = () => loader.CheckRequest(Request(one));

        //Assert
        loader.PassesLanguage.Should().BeFalse();
        loader.Languages.Should().BeNull();
        taken.Should().NotThrow();
        SpeechRunningException thrown = refused.Should().Throw<SpeechRunningException>().Which;
        thrown.Failure.Should().Be(SpeechRunningFailure.InvalidSetting);
        thrown.Message.Should().Be("voxcpm2 does not take the generation overrides 'temperature', 'top_p', 'top_k', "
            + "'repetition_penalty': it samples no tokens - each 0.16 s patch is drawn from seeded noise by a "
            + "flow-matching sampler - so only max_new_tokens and min_new_tokens (counted in patches) apply to it.");
        refusedOne.Should().Throw<SpeechRunningException>()
            .Which.Message.Should().StartWith("voxcpm2 does not take the generation override 'temperature': ");
    }

    /// <summary>A minimum above the default maximum of 4,096 patches is refused unless the maximum is raised too.</summary>
    [Fact]
    public void CheckRequest_refuses_a_minimum_above_the_default_maximum()
    {
        //Arrange
        SpeechModelLoader loader = VoxCpm2SynthesizerFactory.CreateLoader();

        //Act
        Action alone = () => loader.CheckRequest(Request(new Dictionary<string, double> { ["min_new_tokens"] = 5000 }));
        Action raised = () => loader.CheckRequest(Request(
            new Dictionary<string, double> { ["min_new_tokens"] = 5000, ["max_new_tokens"] = 6000 }));

        //Assert
        alone.Should().Throw<SpeechRunningException>().Which.Message.Should().Be(
            "'generation.min_new_tokens' (5000) must not be more than voxcpm2's default max_new_tokens (4096); raise "
            + "'generation.max_new_tokens' as well.");
        raised.Should().NotThrow();
    }

    /// <summary>
    /// The request reaches ModelRunner as VoxCPM2 takes it: the voice as the voice description, the seed and the
    /// patch limits - and no language, whatever the settings file says.
    /// </summary>
    [Fact]
    public async Task SynthesizeAsync_hands_ModelRunner_the_voice_the_seed_and_the_limits_but_no_language()
    {
        //Arrange
        var model = new FakeSpeechModel
        {
            Result = new RunnerSpeechResult(new float[96], 48_000, 1, 1234u, FinishReason.Stop, new SpeechStatistics
            {
                PromptTokens = 21, GeneratedTokens = 31, AudioTokens = 31, CodecFrames = 124
            })
        };
        var loader = new SpeechModelLoader(
            KnownSpeechModels.VoxCpm2, (_, _) => Task.FromResult<ISpeechModel>(model), VoxCpm2SynthesizerFactory.CheckRequest);
        using ISpeechSynthesizer synthesizer = await loader.LoadAsync(Files(), TestContext.Current.CancellationToken);
        var request = new SpeechRequest(
            "Hello there.", "A young woman with a gentle voice", "en", 1234u,
            new Dictionary<string, double> { ["max_new_tokens"] = 100 });

        //Act
        SpeechResult result = await synthesizer.SynthesizeAsync(request, TestContext.Current.CancellationToken);

        //Assert
        RunnerSpeechRequest handed = model.LastRequest;
        handed.Text.Should().Be("Hello there.");
        handed.VoiceDescription.Should().Be("A young woman with a gentle voice");
        handed.Language.Should().BeNull();
        handed.Seed.Should().Be(1234u);
        handed.Options.MaxNewTokens.Should().Be(100);
        handed.Options.Temperature.Should().BeNull();
        result.Language.Should().BeNull();
        result.SampleRate.Should().Be(48_000);
        result.Stats.CodecFrames.Should().Be(124);
    }

    /// <summary>
    /// ModelRunner's own refusal of a sampling override - a backstop for a request that skipped the check - is a
    /// settings error, not a generation failure.
    /// </summary>
    [Fact]
    public async Task SynthesizeAsync_reports_ModelRunners_refusal_of_an_override_as_a_settings_error()
    {
        //Arrange
        var model = new FakeSpeechModel
        {
            Failure = new NotSupportedException("VoxCPM2 does not sample tokens, so SpeechGenerationOptions.Temperature has no meaning for it")
        };
        var loader = new SpeechModelLoader(KnownSpeechModels.VoxCpm2, (_, _) => Task.FromResult<ISpeechModel>(model));
        using ISpeechSynthesizer synthesizer = await loader.LoadAsync(Files(), TestContext.Current.CancellationToken);

        //Act
        Func<Task> act = () => synthesizer.SynthesizeAsync(
            Request(new Dictionary<string, double> { ["temperature"] = 0.7 }), TestContext.Current.CancellationToken);

        //Assert
        SpeechRunningException thrown = (await act.Should().ThrowAsync<SpeechRunningException>()).Which;
        thrown.Failure.Should().Be(SpeechRunningFailure.InvalidSetting);
        thrown.Message.Should().StartWith("voxcpm2 cannot honour a generation override: ");
    }

    /// <summary>What a generated token is, per model, in the summary's words.</summary>
    [Fact]
    public void DescribeToken_names_each_models_unit()
    {
        //Assert
        KnownSpeechModels.DescribeToken(KnownSpeechModels.VoxCpm2).Should().Be("one 0.16 s patch (4 latent frames of 40 ms)");
        KnownSpeechModels.DescribeToken(KnownSpeechModels.Qwen3TtsVoiceDesign).Should().Be("one talker code, which is one 80 ms frame");
        KnownSpeechModels.DescribeToken(KnownSpeechModels.Maya1).Should().Be("one SNAC code (7 make one 85.3 ms frame)");
        KnownSpeechModels.DescribeToken("other").Should().BeNull();
    }

    private static SpeechRequest Request(IReadOnlyDictionary<string, double> generation)
    {
        return new SpeechRequest("Hello.", "A warm voice.", null, 7u, generation);
    }

    private static SpeechModelComponent Bundle(string folder, params string[] names)
    {
        var files = new List<KeyValuePair<string, string>>();
        foreach (string name in names)
        {
            files.Add(new KeyValuePair<string, string>(name, Path.Combine(folder, "sha256-" + name)));
        }

        return new SpeechModelComponent(KnownSpeechModels.SpeechModelOnnxRole, OnnxName, "onnx", null, files);
    }

    private static SpeechModelFiles Files(params SpeechModelComponent[] components)
    {
        return new SpeechModelFiles(KnownSpeechModels.VoxCpm2, components);
    }
}
