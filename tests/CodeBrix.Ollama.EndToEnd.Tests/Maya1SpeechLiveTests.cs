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
/// Maya1, end to end, on the real model: the GGUF the store converted from the publisher's checkpoint and the
/// SNAC decoder the store exported, loaded by the runner through its public speech contract, speaking a
/// sentence with a fixed seed.
/// </summary>
/// <remarks>
/// <para>
/// WHAT IS CHECKED is what can be checked about speech without a listener: the prompt's tokens are the ones the
/// inference spec worked out from the publisher's tokenizer; the model ends the audio itself; the audio is not
/// silent, not clipped and at a plausible level; a longer sentence makes longer audio; and the same seed makes
/// the same samples. The WAV files are left behind - in 16-bit PCM and in float - so that a maintainer can listen.
/// </para>
/// <para>
/// GATED by CODEBRIX_OLLAMA_RUN_LIVE_TESTS=1 and by <see cref="TestGates.SpeechStoreDirectory"/> naming a store
/// that already holds <see cref="SpeechStore.Maya1Gguf"/> and <see cref="SpeechStore.SnacDecoder"/>. The model is
/// 6.6 GB at BF16 and is memory-mapped; run nothing else large beside it.
/// </para>
/// </remarks>
public sealed class Maya1SpeechLiveTests
{
    private const string CardDescription =
        "Realistic male voice in the 30s age with american accent. Normal pitch, warm timbre, conversational pacing.";

    private const string CardText =
        "Hello! This is Maya1 <laugh_harder> the best open source voice AI model with emotions.";

    /// <summary>
    /// The inference spec's first vector, less the framing ids: the tokens of the card's example as an independent
    /// re-implementation of tokenizer.json produced them. (A copy of the vector the runner's own unit tests hold the
    /// framing to; no test project references another.)
    /// </summary>
    private static readonly int[] CardMiddle =
    {
        27, 4789, 429, 13058, 4633, 8762, 7899, 304, 279, 220, 966, 82, 4325, 449, 39542, 30200, 13,
        18944, 9846, 11, 8369, 6935, 21152, 11, 7669, 1697, 83240, 13, 760, 22691, 0, 1115, 374, 51444, 16, 220,
        156952, 279, 1888, 1825, 2592, 7899, 15592, 1646, 449, 21958, 13,
    };

    /// <summary>The spec's second vector, less the framing ids.</summary>
    private static readonly int[] ShortMiddle = { 27, 4789, 429, 32, 8369, 65271, 13, 760, 21694, 220, 156956, 5509, 13 };

    private readonly ITestOutputHelper _output;

    /// <summary>Takes the output the measurements go to.</summary>
    /// <param name="output">Where each run reports what it measured.</param>
    public Maya1SpeechLiveTests(ITestOutputHelper output)
    {
        _output = output;
    }

    [EnvPathGatedFact(TestGates.SpeechStoreDirectory, new[] { TestGates.RunLiveTests })]
    public async Task the_specs_prompt_vectors_are_what_the_real_gguf_tokenizer_produces()
    {
        //Arrange
        CancellationToken cancellationToken = TestContext.Current.CancellationToken;
        using ModelStore store = SpeechStore.Open();
        ResolvedModel resolved = await store.ResolveAsync(SpeechStore.Maya1Gguf, cancellationToken);

        await using IRunningModel model = await Runner.LoadAsync(
            new ModelRunnerOptions
            {
                ModelPath = resolved.ModelPath,
                ContextSize = 512,
                GpuLayers = 0,
                UseExtraBufferTypes = false,
            },
            cancellationToken);

        //Act
        IReadOnlyList<int> card = await model.TokenizeAsync(
            "<description=\"" + CardDescription + "\"> " + CardText, false, true, cancellationToken);
        IReadOnlyList<int> shortOne = await model.TokenizeAsync(
            "<description=\"A warm narrator.\"> Hi <sigh> ok.", false, true, cancellationToken);
        IReadOnlyList<int> hello = await model.TokenizeAsync("Hello world", false, true, cancellationToken);
        IReadOnlyList<int> withBos = await model.TokenizeAsync("Hello world", true, true, cancellationToken);

        //Assert
        _output.WriteLine($"card example: {card.Count} tokens; short example: {shortOne.Count} tokens");
        model.Details.VocabularySize.Should().Be(156960);
        card.Should().Equal(CardMiddle);
        shortOne.Should().Equal(ShortMiddle);
        hello.Should().Equal(9906, 1917);
        withBos.Should().Equal(128000, 9906, 1917);
        (await model.TokenizeAsync("<custom_token_3>", false, true, cancellationToken)).Should().Equal(128259);
        (await model.TokenizeAsync("<custom_token_2>", false, false, cancellationToken)).Should().Equal(128258);
        (await model.TokenizeAsync("<laugh_harder>", false, true, cancellationToken)).Should().Equal(156952);
    }

    [EnvPathGatedFact(TestGates.SpeechStoreDirectory, new[] { TestGates.RunLiveTests })]
    public async Task maya1_speaks_the_cards_sentence_repeatably_and_a_longer_text_takes_longer()
    {
        //Arrange
        CancellationToken cancellationToken = TestContext.Current.CancellationToken;
        using ModelStore store = SpeechStore.Open();
        ResolvedModel resolved = await store.ResolveAsync(SpeechStore.Maya1Gguf, cancellationToken);
        Dictionary<string, string> codec = await SpeechStore.FilesAsync(store, SpeechStore.SnacDecoder, cancellationToken);
        string folder = SpeechStore.OutputDirectory();

        DateTime loading = DateTime.UtcNow;
        await using ISpeechModel speech = await Maya1SpeechModel.LoadFromFilesAsync(
            resolved.ModelPath, codec, new Maya1Options(), cancellationToken);
        _output.WriteLine($"loaded in {(DateTime.UtcNow - loading).TotalSeconds:F1} s");

        SpeechRequest card = new SpeechRequest(CardText) { VoiceDescription = CardDescription, Seed = 1234 };
        SpeechRequest brief = new SpeechRequest("Good morning.") { VoiceDescription = CardDescription, Seed = 1234 };

        //Act
        SpeechResult first = await speech.SynthesizeAsync(card, cancellationToken);
        await first.SaveAsync(Path.Combine(folder, "maya1-card-seed1234-pcm16.wav"), WaveSampleFormat.Pcm16, cancellationToken);
        await first.SaveAsync(Path.Combine(folder, "maya1-card-seed1234-float32.wav"), WaveSampleFormat.Float32, cancellationToken);
        Report("card sentence", first);

        SpeechResult again = await speech.SynthesizeAsync(card, cancellationToken);
        Report("card sentence, same seed again", again);

        SpeechResult shorter = await speech.SynthesizeAsync(brief, cancellationToken);
        await shorter.SaveAsync(Path.Combine(folder, "maya1-brief-seed1234-pcm16.wav"), WaveSampleFormat.Pcm16, cancellationToken);
        Report("brief sentence", shorter);

        //Assert
        speech.Metadata.Kind.Should().Be("maya1");
        speech.Metadata.SampleRate.Should().Be(24000);
        speech.Metadata.InlineTags.Should().Contain("<laugh_harder>");

        foreach (SpeechResult result in new[] { first, shorter })
        {
            result.FinishReason.Should().Be(FinishReason.Stop);
            result.SampleRate.Should().Be(24000);
            result.Channels.Should().Be(1);
            result.Seed.Should().Be(1234u);
            result.Statistics.DiscardedTokens.Should().Be(0);
            result.Statistics.AudioTokens.Should().Be(result.Statistics.CodecFrames * 7);
            result.Samples.Length.Should().Be((result.Statistics.CodecFrames - 1) * 2048);
            CheckAudio(result);
        }

        // Fifteen words and a laugh; two words. Speech is roughly 2 to 4 words a second.
        first.Duration.TotalSeconds.Should().BeInRange(2.0, 14.0);
        shorter.Duration.TotalSeconds.Should().BeInRange(0.3, 4.0);
        first.Duration.Should().BeGreaterThan(shorter.Duration + TimeSpan.FromSeconds(1));

        again.Samples.Should().Equal(first.Samples);
    }

    private void Report(string label, SpeechResult result)
    {
        SpeechStatistics s = result.Statistics;
        _output.WriteLine(
            $"{label}: {result.Duration.TotalSeconds:F2} s ({result.Samples.Length} samples), finish {result.FinishReason}, "
            + $"seed {result.Seed}, rms {Rms(result.Samples):F4}, peak {result.Samples.Max(v => Math.Abs(v)):F4}; "
            + $"prompt {s.PromptTokens} tokens in {s.PromptDuration.TotalSeconds:F2} s, generated {s.GeneratedTokens} tokens "
            + $"({s.CodecFrames} frames, {s.DiscardedTokens} discarded) in {s.GenerationDuration.TotalSeconds:F2} s = "
            + $"{s.TokensPerSecond:F1} tokens/s, decode {s.DecodeDuration.TotalSeconds:F2} s, total {s.TotalDuration.TotalSeconds:F2} s, "
            + $"real-time factor {s.TotalDuration.TotalSeconds / Math.Max(result.Duration.TotalSeconds, 1e-9):F2}");
    }

    private static void CheckAudio(SpeechResult result)
    {
        float[] samples = result.Samples;
        samples.Should().OnlyContain(v => float.IsFinite(v) && v > -1f && v < 1f);

        double rms = Rms(samples);
        rms.Should().BeInRange(0.01, 0.5);

        // No stretch of clipping: a run of more than a millisecond at the tanh's limit would be audible.
        int run = 0;
        int longest = 0;
        foreach (float value in samples)
        {
            run = Math.Abs(value) >= 0.99f ? run + 1 : 0;
            longest = Math.Max(longest, run);
        }

        longest.Should().BeLessThan(24);

        // Speech, not a hum: the level moves. Over 20 ms windows, some are well above the average level and
        // some well below it.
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
