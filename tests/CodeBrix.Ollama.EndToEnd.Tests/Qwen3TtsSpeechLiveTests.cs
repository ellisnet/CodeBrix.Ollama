using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using CodeBrix.Ollama.ModelManager;
using CodeBrix.Ollama.ModelRunner;
using SilverAssertions;
using Xunit;

//The two libraries carry FLAT namespaces under CodeBrix.Ollama, so inside a namespace of this project the
//name ModelRunner reaches the NAMESPACE rather than the class of that name. The alias says which is meant.
using Runner = CodeBrix.Ollama.ModelRunner.ModelRunner;

namespace CodeBrix.Ollama.EndToEnd.Tests;

/// <summary>
/// Qwen3-TTS, end to end, on the real model: the talker and projector the store converted from the publisher's
/// VoiceDesign checkpoint - resolved by name, the talker as <c>ModelPath</c> and the projector as
/// <c>ProjectorPaths[0]</c> - loaded by the runner through its public speech contract, speaking two sentences
/// in two described voices with fixed seeds; and the Base checkpoint, when the store has it, speaking without a
/// description as a check of the shared path.
/// </summary>
/// <remarks>
/// <para>
/// WHAT IS CHECKED is what can be checked about speech without a listener: the real tokenizer splits the two
/// prompt strings where the reference's slices expect; the pair loads as VoiceDesign with its ten languages;
/// the model ends the audio itself (end-of-speech, not the limit); every frame is 1,920 samples; the audio is
/// not silent, not clipped and its level moves like speech; the same seed makes the same samples; and the code
/// predictor's temperature changes the frames, which it did not before llama-native-tools patch 002. The WAV files
/// are left behind in 16-bit PCM under the store's <c>tmp/qwen3tts-live</c>, so that a maintainer can listen.
/// </para>
/// <para>
/// GATED by CODEBRIX_OLLAMA_RUN_LIVE_TESTS=1 and by <see cref="TestGates.SpeechStoreDirectory"/> naming a store
/// that already holds <see cref="SpeechStore.Qwen3TtsVoiceDesign"/>. The talker is 3.5 GB at BF16 and the
/// projector 0.7 GB, both memory-mapped; run nothing else large beside them.
/// </para>
/// </remarks>
public sealed class Qwen3TtsSpeechLiveTests
{
    private const string WarmDescription =
        "A warm, calm female voice in her thirties, speaking slowly and clearly with a gentle smile.";

    private const string GruffDescription =
        "An older man with a deep, gravelly voice, speaking briskly with a slight British accent.";

    private const string FirstText = "The quick brown fox jumps over the lazy dog.";

    private const string SecondText = "Good morning! The coffee is ready, and the train leaves at nine.";

    private readonly ITestOutputHelper _output;

    /// <summary>Takes the output the measurements go to.</summary>
    /// <param name="output">Where each run reports what it measured.</param>
    public Qwen3TtsSpeechLiveTests(ITestOutputHelper output)
    {
        _output = output;
    }

    [EnvPathGatedFact(TestGates.SpeechStoreDirectory, new[] { TestGates.RunLiveTests })]
    public async Task the_real_tokenizer_splits_the_prompt_strings_where_the_reference_slices_them()
    {
        //Arrange
        CancellationToken cancellationToken = TestContext.Current.CancellationToken;
        using ModelStore store = SpeechStore.Open();
        ResolvedModel resolved = await store.ResolveAsync(SpeechStore.Qwen3TtsVoiceDesign, cancellationToken);

        await using IRunningModel model = await Runner.LoadAsync(
            new ModelRunnerOptions { ModelPath = resolved.ModelPath, ContextSize = 256, GpuLayers = 0 },
            cancellationToken);

        //Act
        IReadOnlyList<int> text = await model.TokenizeAsync(
            "<|im_start|>assistant\n" + FirstText + "<|im_end|>\n<|im_start|>assistant\n", false, true, cancellationToken);
        IReadOnlyList<int> description = await model.TokenizeAsync(
            "<|im_start|>user\n" + WarmDescription + "<|im_end|>\n", false, true, cancellationToken);
        IReadOnlyList<int> controls = await model.TokenizeAsync(
            "<tts_pad><tts_text_bos><tts_text_eod><|codec_pad|><|codec_bos|><|codec_eos_token|><|codec_nothink|><|codec_language_english|>",
            false, true, cancellationToken);

        //Assert
        _output.WriteLine($"text string: {text.Count} tokens [{string.Join(", ", text)}]");
        _output.WriteLine($"description string: {description.Count} tokens");
        resolved.ProjectorPaths.Should().HaveCount(1);
        model.Details.Architecture.Should().Be("qwen3tts");
        model.Details.VocabularySize.Should().Be(155008);
        text.Take(3).Should().Equal(151644, 77091, 198);
        text.Skip(text.Count - 5).Should().Equal(151645, 198, 151644, 77091, 198);
        text.Skip(3).Take(text.Count - 8).All(token => token < 151643).Should().BeTrue();
        description.Take(3).Should().Equal(151644, 872, 198);
        description.Skip(description.Count - 2).Should().Equal(151645, 198);
        controls.Should().Equal(151671, 151672, 151673, 154084, 154085, 154086, 154091, 153986);
    }

    [EnvPathGatedFact(TestGates.SpeechStoreDirectory, new[] { TestGates.RunLiveTests })]
    public async Task voicedesign_speaks_two_sentences_in_two_described_voices_repeatably()
    {
        //Arrange
        CancellationToken cancellationToken = TestContext.Current.CancellationToken;
        using ModelStore store = SpeechStore.Open();
        ResolvedModel resolved = await store.ResolveAsync(SpeechStore.Qwen3TtsVoiceDesign, cancellationToken);
        string folder = SpeechStore.OutputDirectory("qwen3tts-live");

        DateTime loading = DateTime.UtcNow;
        await using ISpeechModel speech = await Qwen3TtsSpeechModel.LoadFromFilesAsync(
            resolved.ModelPath, resolved.ProjectorPaths[0], new Qwen3TtsOptions(), cancellationToken);
        _output.WriteLine($"loaded in {(DateTime.UtcNow - loading).TotalSeconds:F1} s");

        SpeechRequest warm = new SpeechRequest(FirstText) { VoiceDescription = WarmDescription, Language = "en", Seed = 1234 };
        SpeechRequest gruff = new SpeechRequest(SecondText) { VoiceDescription = GruffDescription, Seed = 42 };

        //Act
        SpeechResult first = await speech.SynthesizeAsync(warm, cancellationToken);
        await first.SaveAsync(Path.Combine(folder, "qwen3tts-voicedesign-warm-en-seed1234-pcm16.wav"), WaveSampleFormat.Pcm16, cancellationToken);
        Report("warm voice, language en, seed 1234", first);

        SpeechResult second = await speech.SynthesizeAsync(gruff, cancellationToken);
        await second.SaveAsync(Path.Combine(folder, "qwen3tts-voicedesign-gruff-auto-seed42-pcm16.wav"), WaveSampleFormat.Pcm16, cancellationToken);
        Report("gruff voice, language auto, seed 42", second);

        SpeechResult again = await speech.SynthesizeAsync(warm, cancellationToken);
        Report("warm voice, same seed again", again);

        //Assert
        speech.Metadata.Kind.Should().Be("qwen3-tts");
        speech.Metadata.SampleRate.Should().Be(24000);
        speech.Metadata.Channels.Should().Be(1);
        speech.Metadata.AcceptsVoiceDescription.Should().BeTrue();
        speech.Metadata.Languages.Should().Equal("en", "de", "es", "zh", "ja", "fr", "ko", "ru", "it", "pt");

        foreach ((SpeechResult result, uint seed) in new[] { (first, 1234u), (second, 42u) })
        {
            result.FinishReason.Should().Be(FinishReason.Stop);
            result.Seed.Should().Be(seed);
            CheckResult(result);
        }

        // The prompt: description string + text string + the preamble rows (10 with a language, 9 without).
        first.Statistics.PromptTokens.Should().BeGreaterThan(25);
        again.Samples.Should().Equal(first.Samples);
    }

    /// <summary>
    /// The code predictor's temperature reaches the projector's graph: at the same seed, 0.9 (the reference's)
    /// and 1.0 give different frames. Before llama-native-tools patch 002 the graph ignored it, and the two were
    /// the same samples.
    /// </summary>
    [EnvPathGatedFact(TestGates.SpeechStoreDirectory, new[] { TestGates.RunLiveTests })]
    public async Task the_code_predictors_temperature_reaches_the_projector()
    {
        //Arrange
        CancellationToken cancellationToken = TestContext.Current.CancellationToken;
        using ModelStore store = SpeechStore.Open();
        ResolvedModel resolved = await store.ResolveAsync(SpeechStore.Qwen3TtsVoiceDesign, cancellationToken);
        SpeechRequest request = new SpeechRequest(FirstText)
        {
            VoiceDescription = WarmDescription,
            Language = "en",
            Seed = 5,
            Options = new SpeechGenerationOptions { MaxNewTokens = 6 },
        };

        //Act
        SpeechResult reference = await SynthesizeWithSubtalkerAsync(resolved, 0.9f, request, cancellationToken);
        SpeechResult hotter = await SynthesizeWithSubtalkerAsync(resolved, 1.0f, request, cancellationToken);

        //Assert
        reference.FinishReason.Should().Be(FinishReason.Length);
        reference.Statistics.CodecFrames.Should().Be(6);
        hotter.Samples.Length.Should().Be(reference.Samples.Length);
        hotter.Samples.Should().NotEqual(reference.Samples);
    }

    /// <summary>
    /// A second synthesis while one runs is refused rather than queued; a cancelled synthesis ends with
    /// cancellation; and the model synthesizes normally after both, the same samples as before for the same seed.
    /// </summary>
    [EnvPathGatedFact(TestGates.SpeechStoreDirectory, new[] { TestGates.RunLiveTests })]
    public async Task concurrency_is_refused_and_cancellation_leaves_the_model_usable()
    {
        //Arrange
        CancellationToken cancellationToken = TestContext.Current.CancellationToken;
        using ModelStore store = SpeechStore.Open();
        ResolvedModel resolved = await store.ResolveAsync(SpeechStore.Qwen3TtsVoiceDesign, cancellationToken);
        await using ISpeechModel speech = await Qwen3TtsSpeechModel.LoadFromFilesAsync(
            resolved.ModelPath, resolved.ProjectorPaths[0], new Qwen3TtsOptions(), cancellationToken);
        SpeechRequest brief = new SpeechRequest(SecondText)
        {
            VoiceDescription = GruffDescription,
            Seed = 9,
            Options = new SpeechGenerationOptions { MaxNewTokens = 12 },
        };

        SpeechResult before = await speech.SynthesizeAsync(brief, cancellationToken);

        //Act
        Task<SpeechResult> running = speech.SynthesizeAsync(brief, cancellationToken);
        Func<Task> second = () => speech.SynthesizeAsync(brief, cancellationToken);
        Exception refused = (await second.Should().ThrowAsync<InferenceException>()).Which;
        SpeechResult first = await running;

        using CancellationTokenSource cancellation = new CancellationTokenSource(TimeSpan.FromMilliseconds(300));
        Func<Task> cancelled = () => speech.SynthesizeAsync(
            new SpeechRequest(SecondText) { VoiceDescription = GruffDescription, Seed = 9 }, cancellation.Token);
        await cancelled.Should().ThrowAsync<OperationCanceledException>();

        SpeechResult after = await speech.SynthesizeAsync(brief, cancellationToken);

        //Assert
        refused.Message.Should().Contain("already synthesizing");
        first.Samples.Should().Equal(before.Samples);
        after.Samples.Should().Equal(before.Samples);
        after.FinishReason.Should().Be(FinishReason.Length);
        after.Statistics.CodecFrames.Should().Be(12);
    }

    private static async Task<SpeechResult> SynthesizeWithSubtalkerAsync(
        ResolvedModel resolved, float temperature, SpeechRequest request, CancellationToken cancellationToken)
    {
        await using ISpeechModel speech = await Qwen3TtsSpeechModel.LoadFromFilesAsync(
            resolved.ModelPath, resolved.ProjectorPaths[0], new Qwen3TtsOptions { SubtalkerTemperature = temperature },
            cancellationToken);
        return await speech.SynthesizeAsync(request, cancellationToken);
    }

    [EnvPathGatedFact(TestGates.SpeechStoreDirectory, new[] { TestGates.RunLiveTests })]
    public async Task base_speaks_without_a_description_or_a_reference()
    {
        //Arrange
        CancellationToken cancellationToken = TestContext.Current.CancellationToken;
        using ModelStore store = SpeechStore.Open();
        ResolvedModel resolved;
        try
        {
            resolved = await store.ResolveAsync(SpeechStore.Qwen3TtsBase, cancellationToken);
        }
        catch (Exception error) when (error is not OperationCanceledException)
        {
            Assert.Skip($"The store has no {SpeechStore.Qwen3TtsBase}: {error.Message}");
            return;
        }

        string folder = SpeechStore.OutputDirectory("qwen3tts-live");
        await using ISpeechModel speech = await Qwen3TtsSpeechModel.LoadFromFilesAsync(
            resolved.ModelPath, resolved.ProjectorPaths[0], new Qwen3TtsOptions(), cancellationToken);

        //Act
        SpeechResult result = await speech.SynthesizeAsync(
            new SpeechRequest(FirstText) { Language = "en", Seed = 7, VoiceDescription = "ignored by Base" }, cancellationToken);
        await result.SaveAsync(Path.Combine(folder, "qwen3tts-base-en-seed7-pcm16.wav"), WaveSampleFormat.Pcm16, cancellationToken);
        Report("Base, no description, language en, seed 7", result);

        //Assert
        speech.Metadata.Kind.Should().Be("qwen3-tts");
        speech.Metadata.AcceptsVoiceDescription.Should().BeFalse();
        result.Seed.Should().Be(7u);
        result.Statistics.CodecFrames.Should().BeGreaterThan(0);
        result.Samples.Length.Should().Be(result.Statistics.CodecFrames * Qwen3TtsSpeechModel.SamplesPerFrame);
        result.Samples.Should().OnlyContain(v => float.IsFinite(v) && v >= -1f && v <= 1f);
    }

    private void Report(string label, SpeechResult result)
    {
        SpeechStatistics s = result.Statistics;
        _output.WriteLine(
            $"{label}: {result.Duration.TotalSeconds:F2} s ({result.Samples.Length} samples), finish {result.FinishReason}, "
            + $"seed {result.Seed}, rms {Rms(result.Samples):F4}, peak {result.Samples.Max(v => Math.Abs(v)):F4}; "
            + $"prompt {s.PromptTokens} rows in {s.PromptDuration.TotalSeconds:F2} s, {s.CodecFrames} frames in "
            + $"{s.GenerationDuration.TotalSeconds:F2} s = {s.TokensPerSecond:F1} frames/s, code2wav {s.DecodeDuration.TotalSeconds:F2} s, "
            + $"total {s.TotalDuration.TotalSeconds:F2} s, real-time factor "
            + $"{s.TotalDuration.TotalSeconds / Math.Max(result.Duration.TotalSeconds, 1e-9):F2}");
    }

    private static void CheckResult(SpeechResult result)
    {
        result.SampleRate.Should().Be(24000);
        result.Channels.Should().Be(1);
        result.Statistics.DiscardedTokens.Should().Be(0);
        result.Statistics.GeneratedTokens.Should().Be(result.Statistics.CodecFrames);
        result.Samples.Length.Should().Be(result.Statistics.CodecFrames * Qwen3TtsSpeechModel.SamplesPerFrame);

        // Nine to twelve words: speech is roughly 2 to 4 words a second.
        result.Duration.TotalSeconds.Should().BeInRange(1.5, 10.0);

        float[] samples = result.Samples;
        samples.Should().OnlyContain(v => float.IsFinite(v) && v >= -1f && v <= 1f);

        double rms = Rms(samples);
        rms.Should().BeInRange(0.01, 0.5);

        // No stretch of clipping: a run of more than a millisecond at code2wav's clamp would be audible.
        int run = 0;
        int longest = 0;
        foreach (float value in samples)
        {
            run = Math.Abs(value) >= 0.99f ? run + 1 : 0;
            longest = Math.Max(longest, run);
        }

        longest.Should().BeLessThan(24);

        // Speech, not a hum: over 20 ms windows, some are well above the average level and some well below it.
        const int window = 480;
        int quiet = 0;
        int loud = 0;
        for (int start = 0; start + window <= samples.Length; start += window)
        {
            double level = Rms(samples.AsSpan(start, window).ToArray());
            if (level < rms * 0.5) quiet++;
            if (level > rms * 1.2) loud++;
        }

        quiet.Should().BeGreaterThan(0);
        loud.Should().BeGreaterThan(0);
    }

    private static double Rms(float[] samples)
    {
        double energy = 0;
        foreach (float value in samples) energy += (double)value * value;
        return samples.Length == 0 ? 0 : Math.Sqrt(energy / samples.Length);
    }
}
