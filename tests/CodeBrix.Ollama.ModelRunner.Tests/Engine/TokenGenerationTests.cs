using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using SilverAssertions;
using Xunit;

namespace CodeBrix.Ollama.ModelRunner.Tests;

/// <summary>
/// The token-level generation path on the tiny conformance model: the chain it builds in each order, stop
/// tokens, the minimum length, the penalty over the prompt, the length and context limits, and a seed's
/// repeatability.
/// </summary>
/// <remarks>
/// The conformance model has no tokenizer, which is exactly what this path does not need: token ids go in and
/// token ids come out. Greedy steps are held to the engine's own logits for the same prompt, read through the
/// decode hook, so each assertion says what the sampler chain must have done with them.
/// </remarks>
public sealed class TokenGenerationTests
{
    private static ModelRunnerOptions Options() =>
        new ModelRunnerOptions
        {
            ModelPath = TestVectors.ConformanceModelPath,
            GpuLayers = 0,
            ContextSize = 64,
            FlashAttention = FlashAttentionMode.Disabled,
        };

    private static IReadOnlyList<int> Prompt => EngineExpectedLogits.Prompt;

    private static TokenGenerationRequest Greedy(IReadOnlyList<int> prompt, int maxNewTokens) =>
        new TokenGenerationRequest
        {
            PromptTokens = prompt,
            MaxNewTokens = maxNewTokens,
            StopOnEndOfGeneration = false,
            Sampling = new SamplingOptions { Temperature = 0f, RepeatLastN = 0 },
        };

    /// <summary>The transformers order: temperature before the truncations, and the stop tokens held back after the penalty.</summary>
    [Fact]
    public async Task The_transformers_chain_runs_temperature_before_the_truncations()
    {
        //Arrange
        await using IRunningModel model = await ModelRunner.LoadAsync(Options(), TestContext.Current.CancellationToken);
        RunningModel engine = (RunningModel)model;
        TokenGenerationRequest request = new TokenGenerationRequest
        {
            PromptTokens = Prompt,
            MaxNewTokens = 100,
            MinNewTokens = 28,
            StopTokens = new[] { 5 },
            StopOnEndOfGeneration = false,
            Order = TokenSamplerOrder.Transformers,
            PenalizePrompt = true,
            Sampling = new SamplingOptions { Temperature = 0.4f, TopK = 50, TopP = 0.9f, RepeatPenalty = 1.1f, RepeatLastN = -1, Seed = 1 },
        };

        //Act
        IReadOnlyList<string> names = await engine.DescribeTokenSamplersAsync(request, TestContext.Current.CancellationToken);

        //Assert
        names.Should().Equal("penalties", "logit-bias", "temp", "top-k", "top-p", "dist");
    }

    /// <summary>The engine order is the public road's: temperature last, before the draw.</summary>
    [Fact]
    public async Task The_engine_chain_runs_temperature_last()
    {
        //Arrange
        await using IRunningModel model = await ModelRunner.LoadAsync(Options(), TestContext.Current.CancellationToken);
        RunningModel engine = (RunningModel)model;
        TokenGenerationRequest request = new TokenGenerationRequest
        {
            PromptTokens = Prompt,
            MaxNewTokens = 10,
            Order = TokenSamplerOrder.Engine,
            Sampling = new SamplingOptions { Temperature = 0.4f, TopK = 50, TopP = 0.9f, MinP = 0.05f, RepeatPenalty = 1.1f, RepeatLastN = 64 },
        };

        //Act
        IReadOnlyList<string> names = await engine.DescribeTokenSamplersAsync(request, TestContext.Current.CancellationToken);

        //Assert
        names.Should().Equal("penalties", "top-k", "top-p", "min-p", "temp", "dist");
    }

    /// <summary>No window and no minimum mean no penalties sampler and no logit bias; nought temperature is greedy.</summary>
    [Fact]
    public async Task A_chain_leaves_out_what_does_nothing()
    {
        //Arrange
        await using IRunningModel model = await ModelRunner.LoadAsync(Options(), TestContext.Current.CancellationToken);
        RunningModel engine = (RunningModel)model;

        //Act
        IReadOnlyList<string> names = await engine.DescribeTokenSamplersAsync(Greedy(Prompt, 4), TestContext.Current.CancellationToken);

        //Assert
        names.Should().Equal("greedy");
    }

    /// <summary>Greedy generation takes the most likely token: the engine's own argmax for the prompt.</summary>
    [Fact]
    public async Task Greedy_generation_takes_the_engines_argmax()
    {
        //Arrange
        await using IRunningModel model = await ModelRunner.LoadAsync(Options(), TestContext.Current.CancellationToken);
        RunningModel engine = (RunningModel)model;
        float[] last = await LastRowAsync(engine, Prompt);

        //Act
        TokenGenerationResult result = await engine.GenerateTokensToEndAsync(Greedy(Prompt, 1), TestContext.Current.CancellationToken);

        //Assert
        result.Tokens.Should().Equal(ArgMax(last));
        result.FinishReason.Should().Be(FinishReason.Length);
        result.StopToken.Should().Be(-1);
        result.Statistics.PromptTokens.Should().Be(Prompt.Count);
        result.Statistics.GeneratedTokens.Should().Be(1);
    }

    /// <summary>A stop token ends the generation the moment it is sampled, and is not among the tokens.</summary>
    [Fact]
    public async Task A_stop_token_ends_the_generation_and_is_reported_apart()
    {
        //Arrange
        await using IRunningModel model = await ModelRunner.LoadAsync(Options(), TestContext.Current.CancellationToken);
        RunningModel engine = (RunningModel)model;
        int best = ArgMax(await LastRowAsync(engine, Prompt));
        TokenGenerationRequest request = new TokenGenerationRequest
        {
            PromptTokens = Prompt,
            MaxNewTokens = 8,
            StopTokens = new[] { best },
            StopOnEndOfGeneration = false,
            Sampling = new SamplingOptions { Temperature = 0f, RepeatLastN = 0 },
        };

        //Act
        TokenGenerationResult result = await engine.GenerateTokensToEndAsync(request, TestContext.Current.CancellationToken);

        //Assert
        result.Tokens.Should().BeEmpty();
        result.FinishReason.Should().Be(FinishReason.Stop);
        result.StopToken.Should().Be(best);
    }

    /// <summary>Until the minimum is reached a stop token cannot be sampled at all; the next best is taken instead.</summary>
    [Fact]
    public async Task The_minimum_length_holds_the_stop_tokens_back()
    {
        //Arrange
        await using IRunningModel model = await ModelRunner.LoadAsync(Options(), TestContext.Current.CancellationToken);
        RunningModel engine = (RunningModel)model;
        float[] last = await LastRowAsync(engine, Prompt);
        int best = ArgMax(last);
        float[] withoutBest = (float[])last.Clone();
        withoutBest[best] = float.NegativeInfinity;

        TokenGenerationRequest request = new TokenGenerationRequest
        {
            PromptTokens = Prompt,
            MaxNewTokens = 3,
            MinNewTokens = 3,
            StopTokens = new[] { best },
            StopOnEndOfGeneration = false,
            Sampling = new SamplingOptions { Temperature = 0f, RepeatLastN = 0 },
        };

        //Act
        TokenGenerationResult result = await engine.GenerateTokensToEndAsync(request, TestContext.Current.CancellationToken);

        //Assert
        result.Tokens.Should().HaveCount(3);
        result.Tokens[0].Should().Be(ArgMax(withoutBest));
        result.Tokens.Should().NotContain(best);
        result.FinishReason.Should().Be(FinishReason.Length);
    }

    /// <summary>
    /// With the prompt penalized, every distinct token of the prompt is rescored by the repeat rule before the
    /// choice - and without it, the prompt is not touched, which is the public road's rule.
    /// </summary>
    /// <remarks>
    /// The reference prompt's own favourite is not one of its tokens, so a penalty above one could not move it.
    /// A penalty BELOW one runs the same rule the other way - a positive logit divided by 0.02 is multiplied by
    /// fifty - and lifts the prompt's best-scored token above it, which is just as exact a check that the rule
    /// was applied to the prompt's tokens and to no others.
    /// </remarks>
    [Fact]
    public async Task The_penalty_sees_the_prompt_only_when_asked_to()
    {
        //Arrange
        await using IRunningModel model = await ModelRunner.LoadAsync(Options(), TestContext.Current.CancellationToken);
        RunningModel engine = (RunningModel)model;
        const float penalty = 0.02f;
        float[] last = await LastRowAsync(engine, Prompt);

        float[] penalized = (float[])last.Clone();
        foreach (int token in Prompt.Distinct())
        {
            penalized[token] = penalized[token] <= 0 ? penalized[token] * penalty : penalized[token] / penalty;
        }

        float[] sorted = penalized.OrderByDescending(v => v).ToArray();
        (sorted[0] - sorted[1]).Should().BeGreaterThan(0.01f);
        Prompt.Should().Contain(ArgMax(penalized));
        Prompt.Should().NotContain(ArgMax(last));

        TokenGenerationRequest Request(bool penalizePrompt) => new TokenGenerationRequest
        {
            PromptTokens = Prompt,
            MaxNewTokens = 1,
            StopOnEndOfGeneration = false,
            PenalizePrompt = penalizePrompt,
            ReusePromptCache = false,
            Sampling = new SamplingOptions { Temperature = 0f, RepeatPenalty = penalty, RepeatLastN = -1 },
        };

        //Act
        TokenGenerationResult with = await engine.GenerateTokensToEndAsync(Request(true), TestContext.Current.CancellationToken);
        TokenGenerationResult without = await engine.GenerateTokensToEndAsync(Request(false), TestContext.Current.CancellationToken);

        //Assert
        with.Tokens.Should().Equal(ArgMax(penalized));
        without.Tokens.Should().Equal(ArgMax(last));
    }

    /// <summary>The same seed draws the same tokens; the stream really depends on it.</summary>
    [Fact]
    public async Task A_seed_repeats_its_tokens()
    {
        //Arrange
        await using IRunningModel model = await ModelRunner.LoadAsync(Options(), TestContext.Current.CancellationToken);
        RunningModel engine = (RunningModel)model;

        TokenGenerationRequest Seeded(uint seed) => new TokenGenerationRequest
        {
            PromptTokens = Prompt,
            MaxNewTokens = 24,
            StopOnEndOfGeneration = false,
            ReusePromptCache = false,
            Order = TokenSamplerOrder.Transformers,
            Sampling = new SamplingOptions { Temperature = 1.5f, TopK = 0, TopP = 1f, RepeatLastN = 0, Seed = seed },
        };

        //Act
        TokenGenerationResult first = await engine.GenerateTokensToEndAsync(Seeded(42), TestContext.Current.CancellationToken);
        TokenGenerationResult again = await engine.GenerateTokensToEndAsync(Seeded(42), TestContext.Current.CancellationToken);
        HashSet<string> others = new HashSet<string>();
        for (uint seed = 1; seed <= 4; seed++)
        {
            TokenGenerationResult other = await engine.GenerateTokensToEndAsync(Seeded(seed), TestContext.Current.CancellationToken);
            others.Add(string.Join(",", other.Tokens));
        }

        //Assert
        first.Tokens.Should().HaveCount(24);
        again.Tokens.Should().Equal(first.Tokens);
        others.Count.Should().BeGreaterThan(1);
    }

    /// <summary>A generation that fills the context ends there, with every token it could make.</summary>
    [Fact]
    public async Task A_full_context_ends_the_generation()
    {
        //Arrange
        await using IRunningModel model = await ModelRunner.LoadAsync(Options(), TestContext.Current.CancellationToken);
        RunningModel engine = (RunningModel)model;
        int context = engine.ContextLength;

        //Act
        TokenGenerationResult result = await engine.GenerateTokensToEndAsync(
            Greedy(Prompt, context * 2), TestContext.Current.CancellationToken);

        //Assert
        result.FinishReason.Should().Be(FinishReason.ContextFull);
        result.Tokens.Should().HaveCount(context - Prompt.Count + 1);
    }

    /// <summary>The prompt goes in exactly as given: no beginning-of-sequence token is added and nothing is cached across a fresh request.</summary>
    [Fact]
    public async Task The_prompt_is_evaluated_exactly_as_given()
    {
        //Arrange
        await using IRunningModel model = await ModelRunner.LoadAsync(Options(), TestContext.Current.CancellationToken);
        RunningModel engine = (RunningModel)model;
        TokenGenerationRequest reused = Greedy(Prompt, 1);
        TokenGenerationRequest fresh = new TokenGenerationRequest
        {
            PromptTokens = Prompt,
            MaxNewTokens = 1,
            StopOnEndOfGeneration = false,
            ReusePromptCache = false,
            Sampling = new SamplingOptions { Temperature = 0f, RepeatLastN = 0 },
        };

        //Act
        await engine.GenerateTokensToEndAsync(reused, TestContext.Current.CancellationToken);
        TokenGenerationResult second = await engine.GenerateTokensToEndAsync(reused, TestContext.Current.CancellationToken);
        TokenGenerationResult third = await engine.GenerateTokensToEndAsync(fresh, TestContext.Current.CancellationToken);

        //Assert
        second.Statistics.PromptTokens.Should().Be(Prompt.Count);
        second.Statistics.CachedPromptTokens.Should().Be(Prompt.Count - 1);
        third.Statistics.CachedPromptTokens.Should().Be(0);
        third.Tokens.Should().Equal(second.Tokens);
    }

    /// <summary>Ids outside the vocabulary, and lengths outside their ranges, are refused.</summary>
    [Fact]
    public async Task A_request_outside_the_vocabulary_or_its_ranges_is_refused()
    {
        //Arrange
        await using IRunningModel model = await ModelRunner.LoadAsync(Options(), TestContext.Current.CancellationToken);
        RunningModel engine = (RunningModel)model;

        TokenGenerationRequest badPrompt = Greedy(new[] { 1, 64 }, 1);
        TokenGenerationRequest badStop = new TokenGenerationRequest { PromptTokens = Prompt, MaxNewTokens = 1, StopTokens = new[] { 99 } };
        Action noTokens = () => engine.GenerateTokensAsync(Greedy(Prompt, 0));
        Action minimumAboveMaximum = () => engine.GenerateTokensAsync(new TokenGenerationRequest { PromptTokens = Prompt, MaxNewTokens = 1, MinNewTokens = 2 });
        Action emptyPrompt = () => engine.GenerateTokensAsync(Greedy(Array.Empty<int>(), 1));

        //Act
        Func<Task> prompt = () => engine.GenerateTokensToEndAsync(badPrompt, TestContext.Current.CancellationToken);
        Func<Task> stop = () => engine.GenerateTokensToEndAsync(badStop, TestContext.Current.CancellationToken);

        //Assert
        (await prompt.Should().ThrowAsync<ArgumentOutOfRangeException>()).Which.ParamName.Should().Be("PromptTokens");
        (await stop.Should().ThrowAsync<ArgumentOutOfRangeException>()).Which.ParamName.Should().Be("StopTokens");
        noTokens.Should().Throw<ArgumentOutOfRangeException>();
        minimumAboveMaximum.Should().Throw<ArgumentOutOfRangeException>();
        emptyPrompt.Should().Throw<ArgumentException>();

        // The model is still usable after every refusal.
        TokenGenerationResult after = await engine.GenerateTokensToEndAsync(Greedy(Prompt, 1), TestContext.Current.CancellationToken);
        after.Tokens.Should().HaveCount(1);
    }

    /// <summary>A token generation and a text generation share one gate: the second is refused while the first runs.</summary>
    [Fact]
    public async Task A_second_generation_is_refused_while_one_runs()
    {
        //Arrange
        await using IRunningModel model = await ModelRunner.LoadAsync(Options(), TestContext.Current.CancellationToken);
        RunningModel engine = (RunningModel)model;
        await using IAsyncEnumerator<TokenGenerationUpdate> running =
            engine.GenerateTokensAsync(Greedy(Prompt, 50), TestContext.Current.CancellationToken)
                .GetAsyncEnumerator(TestContext.Current.CancellationToken);
        (await running.MoveNextAsync()).Should().BeTrue();

        //Act
        Func<Task> second = () => engine.GenerateTokensToEndAsync(Greedy(Prompt, 1), TestContext.Current.CancellationToken);

        //Assert
        await second.Should().ThrowAsync<InferenceException>();
    }

    private static async Task<float[]> LastRowAsync(RunningModel engine, IReadOnlyList<int> prompt)
    {
        float[][] rows = await engine.DecodeForLogitsAsync(prompt, TestContext.Current.CancellationToken);
        return rows[rows.Length - 1];
    }

    private static int ArgMax(float[] values)
    {
        int best = 0;
        for (int i = 1; i < values.Length; i++)
        {
            if (values[i] > values[best]) best = i;
        }

        return best;
    }
}
