using System;
using System.Collections.Generic;

namespace CodeBrix.Ollama.ModelRunner;

/// <summary>
/// One generation on the GGUF road that goes in as TOKEN IDS and comes out as token ids, with the controls a
/// model whose output is not text needs: stop tokens of its own, a minimum length, a penalty that sees the
/// prompt as well, and the sampler order its reference inference used.
/// </summary>
/// <remarks>
/// <para>
/// THIS IS THE SEAM THE SPEECH DRIVERS SIT ON, and it is deliberately internal. A speech model's language
/// model writes audio codes rather than text, so nothing in <see cref="GenerationOptions"/> - stop strings, a
/// grammar, text assembled out of UTF-8 pieces - applies to it, and what it does need would be a second set
/// of semantics on the public contract that the managed ONNX road would then have to honour or refuse. Kept
/// here, every driver inside this assembly can use it and no implementer of <see cref="IRunningModel"/> has
/// anything new to answer for.
/// </para>
/// <para>
/// THE PROMPT GOES IN EXACTLY AS GIVEN. No beginning-of-sequence token is added, nothing is tokenized and
/// nothing is rendered: a model whose prompt is built out of its own control tokens builds it itself.
/// </para>
/// </remarks>
internal sealed class TokenGenerationRequest
{
    /// <summary>The prompt, exactly as it is to be evaluated. Required, and at least one token.</summary>
    public IReadOnlyList<int> PromptTokens { get; init; }

    /// <summary>The most tokens to generate, not counting a stop token. At least one.</summary>
    public int MaxNewTokens { get; init; }

    /// <summary>
    /// How many tokens must be generated before a stop token may be: until then every token that would end
    /// the generation is given a logit of minus infinity, which is what transformers'
    /// <c>MinNewTokensLengthLogitsProcessor</c> does. Nought (the default) holds nothing back.
    /// </summary>
    public int MinNewTokens { get; init; }

    /// <summary>
    /// Token ids that end the generation. The stop token itself is reported in
    /// <see cref="TokenGenerationUpdate.StopToken"/> and is not one of the generated tokens. Empty by default.
    /// </summary>
    public IReadOnlyList<int> StopTokens { get; init; } = Array.Empty<int>();

    /// <summary>
    /// Whether the vocabulary's own end-of-generation tokens end the generation as well. True by default;
    /// false makes <see cref="StopTokens"/> the only way it ends short of its length - which is what a
    /// reference that passes <c>eos_token_id</c> explicitly does, since that REPLACES the model's own list.
    /// </summary>
    public bool StopOnEndOfGeneration { get; init; } = true;

    /// <summary>
    /// The sampling parameters, or <see langword="null"/> for <see cref="SamplingOptions"/>' defaults. A
    /// <see cref="SamplingOptions.RepeatLastN"/> of -1 means the whole context, and is honoured.
    /// </summary>
    public SamplingOptions Sampling { get; init; }

    /// <summary>Where temperature runs relative to the truncating samplers. <see cref="TokenSamplerOrder.Engine"/> by default.</summary>
    public TokenSamplerOrder Order { get; init; } = TokenSamplerOrder.Engine;

    /// <summary>
    /// Whether the repeat, frequency and presence penalties see the prompt's tokens as well as the generated
    /// ones - what transformers' <c>RepetitionPenaltyLogitsProcessor</c> and llama.cpp's own <c>main</c> do.
    /// False by default, which is the public road's rule. The prompt is fed to the penalties sampler alone,
    /// so it counts within the window like any generated token.
    /// </summary>
    public bool PenalizePrompt { get; init; }

    /// <summary>
    /// Whether whatever prefix of this prompt the context still holds from the last request may be reused.
    /// True by default. False evaluates the whole prompt afresh, in the same batches every time, which is
    /// what makes a fixed seed reproduce its output on the same build and hardware.
    /// </summary>
    public bool ReusePromptCache { get; init; } = true;

    /// <summary>Checks everything that can be checked without the model.</summary>
    /// <exception cref="ArgumentNullException">The prompt or the stop list is missing.</exception>
    /// <exception cref="ArgumentException">The prompt is empty.</exception>
    /// <exception cref="ArgumentOutOfRangeException">A length is outside its range, or a token id is negative.</exception>
    internal void Validate()
    {
        if (PromptTokens == null) throw new ArgumentNullException(nameof(PromptTokens));
        if (StopTokens == null) throw new ArgumentNullException(nameof(StopTokens));

        if (PromptTokens.Count == 0)
        {
            throw new ArgumentException(
                "A token generation needs at least one prompt token; the engine has nothing to condition on.",
                nameof(PromptTokens));
        }

        if (MaxNewTokens < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(MaxNewTokens), MaxNewTokens,
                "A token generation must be allowed at least one new token.");
        }

        if (MinNewTokens < 0 || MinNewTokens > MaxNewTokens)
        {
            throw new ArgumentOutOfRangeException(nameof(MinNewTokens), MinNewTokens,
                $"The minimum length must be between 0 and {nameof(MaxNewTokens)} ({MaxNewTokens}).");
        }

        foreach (int token in PromptTokens)
        {
            if (token < 0)
            {
                throw new ArgumentOutOfRangeException(nameof(PromptTokens), token, "A token id cannot be negative.");
            }
        }

        foreach (int token in StopTokens)
        {
            if (token < 0)
            {
                throw new ArgumentOutOfRangeException(nameof(StopTokens), token, "A token id cannot be negative.");
            }
        }
    }
}
