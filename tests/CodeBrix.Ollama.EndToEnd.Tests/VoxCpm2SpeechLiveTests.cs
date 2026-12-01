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

namespace CodeBrix.Ollama.EndToEnd.Tests;

/// <summary>
/// VoxCPM2, end to end, on the real model: the bundle of seven ONNX graphs the store exported from the publisher's
/// original checkpoint, loaded by the runner through its public speech contract, speaking one sentence in two
/// designed voices with a fixed seed.
/// </summary>
/// <remarks>
/// <para>
/// WHAT IS CHECKED is what can be checked about speech without a listener: the prompt is the length the
/// tokenizer vectors say; the stop head ends the audio itself; the audio is 48 kHz mono, not silent, not clipped and
/// at a plausible level for the sentence; and the same seed makes the same samples. The WAV files are left behind,
/// in 16-bit PCM and in float, so that a maintainer can listen - the voices should be a young woman's and a
/// middle-aged man's.
/// </para>
/// <para>
/// GATED by CODEBRIX_OLLAMA_RUN_LIVE_TESTS=1 and by <see cref="TestGates.SpeechStoreDirectory"/> naming a store that
/// already holds <see cref="Bundle"/>. The graphs are 3.3 GB and the run is slow - about twenty times slower than
/// real time on an Apple M2 Pro, a few minutes in all - so run nothing else large beside it.
/// </para>
/// </remarks>
public sealed class VoxCpm2SpeechLiveTests
{
    /// <summary>The VoxCPM2 bundle the store's <c>ExportRoute.VoxCpm2</c> wrote from the publisher's checkpoint.</summary>
    public const string Bundle = "hf.co/openbmb/VoxCPM2:7936080b41163874f38610f46f438e2c0757f9fd-onnx";

    private const string Sentence = "Hello, this is VoxCPM speaking from the CodeBrix speech model tester.";
    private const string YoungWoman = "A young woman, gentle and sweet voice";
    private const string DeepMan = "A middle-aged man with a deep, calm voice";

    private readonly ITestOutputHelper _output;

    /// <summary>Takes the output the measurements go to.</summary>
    /// <param name="output">Where each run reports what it measured.</param>
    public VoxCpm2SpeechLiveTests(ITestOutputHelper output)
    {
        _output = output;
    }

    [EnvPathGatedFact(TestGates.SpeechStoreDirectory, new[] { TestGates.RunLiveTests })]
    public async Task voxcpm2_speaks_a_sentence_in_two_designed_voices_and_a_seed_repeats_itself()
    {
        //Arrange
        CancellationToken cancellationToken = TestContext.Current.CancellationToken;
        using ModelStore store = SpeechStore.Open();
        Dictionary<string, string> files = await SpeechStore.FilesAsync(store, Bundle, cancellationToken);
        string folder = OutputDirectory();

        DateTime loading = DateTime.UtcNow;
        await using ISpeechModel speech = await VoxCpm2SpeechModel.LoadFromFilesAsync(files, new VoxCpm2Options(), cancellationToken);
        _output.WriteLine($"loaded in {(DateTime.UtcNow - loading).TotalSeconds:F1} s");

        SpeechRequest woman = new SpeechRequest(Sentence) { VoiceDescription = YoungWoman, Seed = 1234 };
        SpeechRequest man = new SpeechRequest(Sentence) { VoiceDescription = DeepMan, Seed = 1234 };
        SpeechRequest brief = new SpeechRequest("Good morning.") { VoiceDescription = YoungWoman, Seed = 7 };

        //Act
        SpeechResult first = await speech.SynthesizeAsync(woman, cancellationToken);
        await first.SaveAsync(Path.Combine(folder, "voxcpm2-woman-seed1234-pcm16.wav"), WaveSampleFormat.Pcm16, cancellationToken);
        await first.SaveAsync(Path.Combine(folder, "voxcpm2-woman-seed1234-float32.wav"), WaveSampleFormat.Float32, cancellationToken);
        Report("young woman", first);

        SpeechResult second = await speech.SynthesizeAsync(man, cancellationToken);
        await second.SaveAsync(Path.Combine(folder, "voxcpm2-man-seed1234-pcm16.wav"), WaveSampleFormat.Pcm16, cancellationToken);
        Report("middle-aged man", second);

        SpeechResult shortOne = await speech.SynthesizeAsync(brief, cancellationToken);
        SpeechResult again = await speech.SynthesizeAsync(brief, cancellationToken);
        Report("brief", shortOne);

        //Assert
        speech.Metadata.Kind.Should().Be("voxcpm2");
        speech.Metadata.SampleRate.Should().Be(48000);
        speech.Metadata.AcceptsVoiceDescription.Should().BeTrue();

        // The tokenizer vectors: 29 and 32 text tokens, plus <|audio_start|>.
        first.Statistics.PromptTokens.Should().Be(30);
        second.Statistics.PromptTokens.Should().Be(33);

        foreach (SpeechResult result in new[] { first, second, shortOne })
        {
            result.FinishReason.Should().Be(FinishReason.Stop);
            result.SampleRate.Should().Be(48000);
            result.Channels.Should().Be(1);
            result.Statistics.CodecFrames.Should().Be(result.Statistics.AudioTokens * 4);
            result.Samples.Length.Should().Be(result.Statistics.AudioTokens * 7680);
            CheckAudio(result);
        }

        // Twelve words: speech is roughly 2 to 4 words a second. Two words: well under the sentence.
        first.Duration.TotalSeconds.Should().BeInRange(2.0, 9.0);
        second.Duration.TotalSeconds.Should().BeInRange(2.0, 9.0);
        shortOne.Duration.TotalSeconds.Should().BeInRange(0.64, 3.0);
        shortOne.Duration.Should().BeLessThan(first.Duration);

        again.Samples.Should().Equal(shortOne.Samples);
        first.Samples.Should().NotEqual(second.Samples);
    }

    /// <summary>Where the synthesized audio is left: the output variable's folder, or the store's <c>tmp/voxcpm2-live</c>.</summary>
    private static string OutputDirectory()
    {
        string value = Environment.GetEnvironmentVariable(TestGates.SpeechOutputDirectory);
        string folder = string.IsNullOrWhiteSpace(value)
            ? Path.Combine(SpeechStore.Directory(), "tmp", "voxcpm2-live")
            : Path.GetFullPath(value.Trim());

        Directory.CreateDirectory(folder);
        return folder;
    }

    private void Report(string label, SpeechResult result)
    {
        SpeechStatistics s = result.Statistics;
        double perPatch = s.GeneratedTokens == 0 ? 0 : s.GenerationDuration.TotalSeconds / s.GeneratedTokens;
        _output.WriteLine(
            $"{label}: {result.Duration.TotalSeconds:F2} s ({result.Samples.Length} samples), finish {result.FinishReason}, "
            + $"seed {result.Seed}, rms {Rms(result.Samples):F4}, peak {result.Samples.Max(v => Math.Abs(v)):F4}; "
            + $"prompt {s.PromptTokens} tokens in {s.PromptDuration.TotalSeconds:F2} s, {s.AudioTokens} patches kept of "
            + $"{s.GeneratedTokens} generated ({s.Retries} retries) in {s.GenerationDuration.TotalSeconds:F2} s = "
            + $"{perPatch:F2} s a patch, decode {s.DecodeDuration.TotalSeconds:F2} s, total {s.TotalDuration.TotalSeconds:F2} s, "
            + $"real-time factor {s.TotalDuration.TotalSeconds / Math.Max(result.Duration.TotalSeconds, 1e-9):F2}");
    }

    private static void CheckAudio(SpeechResult result)
    {
        float[] samples = result.Samples;
        samples.Should().OnlyContain(v => float.IsFinite(v) && v >= -1f && v <= 1f);

        double rms = Rms(samples);
        rms.Should().BeInRange(0.01, 0.5);

        // No stretch of clipping: a run of more than half a millisecond at the tanh's limit would be audible.
        int run = 0;
        int longest = 0;
        foreach (float value in samples)
        {
            run = Math.Abs(value) >= 0.99f ? run + 1 : 0;
            longest = Math.Max(longest, run);
        }

        longest.Should().BeLessThan(24);

        // Speech, not a hum: over 20 ms windows, some are well above the average level and some well below it.
        const int window = 960;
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
