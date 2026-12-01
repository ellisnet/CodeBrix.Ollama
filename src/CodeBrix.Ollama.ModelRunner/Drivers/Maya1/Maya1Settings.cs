using System;
using System.Collections.Generic;

namespace CodeBrix.Ollama.ModelRunner; //was previously: maya-research/maya1 README.md@b1b9b38 model.generate call (L551-562);

/// <summary>
/// The generation settings one Maya1 synthesis runs under - the model card's, with a request's overrides
/// applied - and the token-level request they become.
/// </summary>
/// <remarks>
/// <para>
/// THE CARD'S CALL is <c>generate(max_new_tokens=2048, min_new_tokens=28, temperature=0.4, top_p=0.9,
/// repetition_penalty=1.1, do_sample=True, eos_token_id=128258)</c>, with transformers 4.57.1's own default of
/// top-k 50 because the call does not name one. Under transformers that is: a repetition penalty over EVERY
/// distinct token of the prompt and the output so far, with no window; end-of-speech masked out until 28
/// tokens are written; then temperature, top-k and top-p, in that order; then the draw; and a stop on 128258
/// only, because naming <c>eos_token_id</c> replaces the configuration's <c>[128009, 128258]</c>.
/// </para>
/// <para>
/// HERE IT BECOMES: a <see cref="TokenGenerationRequest"/> in <see cref="TokenSamplerOrder.Transformers"/>
/// order, with the penalty window set to the whole context (-1) and fed the prompt, end-of-speech as the one
/// stop token held back for the minimum, the vocabulary's own end-of-generation tokens NOT stopping it (the
/// GGUF calls 128009 end-of-sequence, and the model writes it inside every prompt), and the prompt evaluated
/// afresh every time so that a seed reproduces its audio.
/// </para>
/// </remarks>
internal sealed class Maya1Settings
{
    private Maya1Settings(float temperature, float topP, int topK, float repetitionPenalty, int maxNewTokens, int minNewTokens)
    {
        Temperature = temperature;
        TopP = topP;
        TopK = topK;
        RepetitionPenalty = repetitionPenalty;
        MaxNewTokens = maxNewTokens;
        MinNewTokens = minNewTokens;
    }

    /// <summary>The sampling temperature.</summary>
    internal float Temperature { get; }

    /// <summary>The top-p threshold.</summary>
    internal float TopP { get; }

    /// <summary>The top-k count; 0 keeps every token.</summary>
    internal int TopK { get; }

    /// <summary>The repetition penalty.</summary>
    internal float RepetitionPenalty { get; }

    /// <summary>The most tokens to generate.</summary>
    internal int MaxNewTokens { get; }

    /// <summary>The tokens to generate before end-of-speech may be.</summary>
    internal int MinNewTokens { get; }

    /// <summary>The card's settings with a request's overrides applied, each checked against its range.</summary>
    /// <param name="overrides">The request's overrides, or <see langword="null"/> for none.</param>
    /// <returns>The settings.</returns>
    /// <exception cref="ArgumentOutOfRangeException">An override is outside its range.</exception>
    internal static Maya1Settings Resolve(SpeechGenerationOptions overrides)
    {
        SpeechGenerationOptions given = overrides ?? new SpeechGenerationOptions();

        float temperature = given.Temperature ?? Maya1SpeechModel.DefaultTemperature;
        if (!float.IsFinite(temperature) || temperature < 0f)
        {
            throw new ArgumentOutOfRangeException(nameof(SpeechGenerationOptions.Temperature), temperature,
                "The temperature must be finite and at least 0.");
        }

        float topP = given.TopP ?? Maya1SpeechModel.DefaultTopP;
        if (!float.IsFinite(topP) || topP <= 0f || topP > 1f)
        {
            throw new ArgumentOutOfRangeException(nameof(SpeechGenerationOptions.TopP), topP,
                "Top-p must be above 0 and at most 1.");
        }

        int topK = given.TopK ?? Maya1SpeechModel.DefaultTopK;
        if (topK < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(SpeechGenerationOptions.TopK), topK,
                "Top-k must be at least 0; 0 keeps every token.");
        }

        float penalty = given.RepetitionPenalty ?? Maya1SpeechModel.DefaultRepetitionPenalty;
        if (!float.IsFinite(penalty) || penalty <= 0f)
        {
            throw new ArgumentOutOfRangeException(nameof(SpeechGenerationOptions.RepetitionPenalty), penalty,
                "The repetition penalty must be finite and above 0; 1 applies none.");
        }

        int maximum = given.MaxNewTokens ?? Maya1SpeechModel.DefaultMaxNewTokens;
        if (maximum < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(SpeechGenerationOptions.MaxNewTokens), maximum,
                "At least one new token must be allowed.");
        }

        // The card's minimum gives way to a smaller maximum the caller asked for; a minimum the caller asked
        // for does not.
        int minimum = given.MinNewTokens ?? Math.Min(Maya1SpeechModel.DefaultMinNewTokens, maximum);
        if (minimum < 0 || minimum > maximum)
        {
            throw new ArgumentOutOfRangeException(nameof(SpeechGenerationOptions.MinNewTokens), minimum,
                $"The minimum must be at least 0 and at most the maximum ({maximum}).");
        }

        return new Maya1Settings(temperature, topP, topK, penalty, maximum, minimum);
    }

    /// <summary>The token-level request these settings make for a prompt and a seed.</summary>
    /// <param name="prompt">The whole prompt.</param>
    /// <param name="seed">The synthesis's seed.</param>
    /// <returns>The request.</returns>
    internal TokenGenerationRequest ToRequest(IReadOnlyList<int> prompt, uint seed)
    {
        return new TokenGenerationRequest
        {
            PromptTokens = prompt,
            MaxNewTokens = MaxNewTokens,
            MinNewTokens = MinNewTokens,
            StopTokens = new[] { Maya1Vocabulary.EndOfSpeech },
            StopOnEndOfGeneration = false,
            Order = TokenSamplerOrder.Transformers,
            PenalizePrompt = true,
            ReusePromptCache = false,
            Sampling = new SamplingOptions
            {
                Temperature = Temperature,
                TopK = TopK,
                TopP = TopP,
                MinP = 0f,
                TypicalP = 1f,
                RepeatPenalty = RepetitionPenalty,
                RepeatLastN = -1,
                PresencePenalty = 0f,
                FrequencyPenalty = 0f,
                Seed = seed,
            },
        };
    }
}
