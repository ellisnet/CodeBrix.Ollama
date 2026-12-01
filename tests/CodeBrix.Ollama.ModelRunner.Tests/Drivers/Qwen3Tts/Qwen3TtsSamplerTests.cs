using System;
using System.Collections.Generic;
using System.Linq;
using SilverAssertions;
using Xunit;

namespace CodeBrix.Ollama.ModelRunner.Tests;

/// <summary>
/// The talker's sampler against the reference's processors (spec section 3.5): only the 2,048 codebook codes
/// and end-of-speech can be drawn, end-of-speech is held back for the first two frames, the repetition penalty
/// applies once per distinct code already generated, top-k keeps ties, top-p keeps the most likely code, and
/// a seed repeats the draws.
/// </summary>
public sealed class Qwen3TtsSamplerTests
{
    private const int Size = Qwen3TtsVocabulary.CodecVocabularySize;
    private const int Eos = Qwen3TtsVocabulary.CodecEosCode;

    /// <summary>Codes 2048 to 3071 other than end-of-speech are never drawn, however likely the talker makes them.</summary>
    [Fact]
    public void Only_codebook_codes_and_end_of_speech_can_be_drawn()
    {
        //Arrange
        float[] logits = new float[Size];
        logits[3000] = 50f;
        logits[2148] = 50f;
        logits[2049] = 40f;
        logits[17] = 1f;
        Qwen3TtsSampler sampler = new Qwen3TtsSampler(Qwen3TtsSettings.Resolve(new SpeechGenerationOptions { Temperature = 0f }), 1u);

        //Act
        int first = sampler.Next(logits);
        int second = sampler.Next(logits);

        //Assert
        first.Should().Be(17);
        second.Should().Be(17);
    }

    /// <summary>End-of-speech is masked while fewer than the minimum frames exist (2 by default), and allowed from then on.</summary>
    [Fact]
    public void End_of_speech_waits_for_the_minimum()
    {
        //Arrange
        float[] logits = new float[Size];
        logits[Eos] = 30f;
        logits[5] = 1f;
        logits[6] = 0.5f;
        Qwen3TtsSampler sampler = new Qwen3TtsSampler(
            Qwen3TtsSettings.Resolve(new SpeechGenerationOptions { Temperature = 0f, RepetitionPenalty = 1f }), 1u);

        //Act
        int[] codes = { sampler.Next(logits), sampler.Next(logits), sampler.Next(logits) };

        //Assert
        codes.Should().Equal(5, 5, Eos);
        sampler.Generated.Should().Be(2);
    }

    /// <summary>The penalty divides a positive score and multiplies a negative one, once per distinct generated code.</summary>
    [Fact]
    public void The_repetition_penalty_is_transformers()
    {
        //Arrange
        Qwen3TtsSettings settings = Qwen3TtsSettings.Resolve(new SpeechGenerationOptions { Temperature = 0f });
        float[] scores = new float[Size];
        scores[3] = 2.1f;
        scores[4] = -1f;
        scores[5] = 2.1f;
        bool[] seen = new bool[Size];
        seen[3] = true;
        seen[4] = true;

        //Act
        Qwen3TtsSampler.Process(scores, seen, 5, settings, new int[Size]);

        //Assert
        scores[3].Should().Be(2.1f / 1.05f);
        scores[4].Should().Be(-1f * 1.05f);
        scores[5].Should().Be(2.1f);
    }

    /// <summary>Temperature divides; top-k keeps every code tied with the k-th; everything else goes to minus infinity.</summary>
    [Fact]
    public void Top_k_keeps_the_ties_after_temperature()
    {
        //Arrange
        Qwen3TtsSettings settings = Qwen3TtsSettings.Resolve(new SpeechGenerationOptions { Temperature = 0.5f, TopK = 2, RepetitionPenalty = 1f });
        float[] scores = Enumerable.Repeat(-5f, Size).ToArray();
        scores[10] = 3f;
        scores[11] = 2f;
        scores[12] = 2f;
        scores[13] = 1f;

        //Act
        Qwen3TtsSampler.Process(scores, new bool[Size], 5, settings, new int[Size]);

        //Assert
        scores[10].Should().Be(6f);
        scores[11].Should().Be(4f);
        scores[12].Should().Be(4f);
        float.IsNegativeInfinity(scores[13]).Should().BeTrue();
        scores.Count(float.IsFinite).Should().Be(3);
    }

    /// <summary>Top-p removes the least likely codes whose cumulative probability stays within 1 - p, and keeps the most likely.</summary>
    [Fact]
    public void Top_p_removes_the_unlikely_tail()
    {
        //Arrange - probabilities 0.5, 0.3, 0.2 (as logits), everything else impossible
        float[] scores = Enumerable.Repeat(float.NegativeInfinity, Size).ToArray();
        scores[0] = MathF.Log(0.5f);
        scores[1] = MathF.Log(0.3f);
        scores[2] = MathF.Log(0.2f);

        float[] tiny = (float[])scores.Clone();

        //Act
        Qwen3TtsSampler.KeepTopP(scores, 0.75f, new int[Size]);
        Qwen3TtsSampler.KeepTopP(tiny, 0.01f, new int[Size]);

        //Assert - ascending cumulative 0.2 (<= 0.25, removed), 0.5 (kept), 1.0
        float.IsNegativeInfinity(scores[2]).Should().BeTrue();
        float.IsFinite(scores[1]).Should().BeTrue();
        float.IsFinite(scores[0]).Should().BeTrue();
        tiny.Count(float.IsFinite).Should().Be(1);
        float.IsFinite(tiny[0]).Should().BeTrue();
    }

    /// <summary>The draw inverts the cumulative softmax in code order.</summary>
    [Fact]
    public void The_draw_inverts_the_cumulative_distribution()
    {
        //Arrange
        float[] scores = Enumerable.Repeat(float.NegativeInfinity, Size).ToArray();
        scores[7] = 0f;
        scores[9] = 0f;
        scores[2049] = float.NegativeInfinity;

        //Act and assert
        Qwen3TtsSampler.Draw(scores, 0.0).Should().Be(7);
        Qwen3TtsSampler.Draw(scores, 0.49).Should().Be(7);
        Qwen3TtsSampler.Draw(scores, 0.51).Should().Be(9);
        Qwen3TtsSampler.Draw(scores, 0.999999).Should().Be(9);
    }

    /// <summary>The same seed draws the same codes; another seed draws others.</summary>
    [Fact]
    public void A_seed_repeats_the_draws()
    {
        //Arrange
        Random random = new Random(3);
        float[][] frames = Enumerable.Range(0, 40)
            .Select(_ => Enumerable.Range(0, Size).Select(_ => (float)(random.NextDouble() * 4)).ToArray())
            .ToArray();

        //Act
        List<int> first = Run(frames, 77u);
        List<int> again = Run(frames, 77u);
        List<int> other = Run(frames, 78u);

        //Assert
        first.Should().Equal(again);
        first.Should().NotEqual(other);
        first.All(code => code < Qwen3TtsVocabulary.CodebookSize || code == Eos).Should().BeTrue();
    }

    /// <summary>The default top-k of 50 means no more than 50 different codes can come out of one distribution.</summary>
    [Fact]
    public void The_default_top_k_limits_the_candidates()
    {
        //Arrange
        float[] logits = Enumerable.Range(0, Size).Select(code => code < 2048 ? code / 100f : 0f).ToArray();
        HashSet<int> drawn = new HashSet<int>();

        //Act
        for (uint seed = 0; seed < 400; seed++)
        {
            Qwen3TtsSampler sampler = new Qwen3TtsSampler(Qwen3TtsSettings.Resolve(null), seed);
            drawn.Add(sampler.Next(logits));
        }

        //Assert
        drawn.All(code => code >= 2048 - 50 && code < 2048).Should().BeTrue();
    }

    private static List<int> Run(float[][] frames, uint seed)
    {
        Qwen3TtsSampler sampler = new Qwen3TtsSampler(Qwen3TtsSettings.Resolve(null), seed);
        return frames.Select(frame => sampler.Next(frame)).ToList();
    }
}
