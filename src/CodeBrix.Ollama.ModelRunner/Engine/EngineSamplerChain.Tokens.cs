using System;
using System.Collections.Generic;

namespace CodeBrix.Ollama.ModelRunner; //was previously: huggingface/transformers generation/utils.py@v4.57.1 (processor order only);

/// <summary>
/// The token-level half of the sampler chain: the chain a <see cref="TokenGenerationRequest"/> runs under,
/// built by hand in the order the request names, with the stop tokens held back for a minimum length and the
/// penalty told about the prompt when the request asks for it.
/// </summary>
/// <remarks>
/// <para>
/// THE CHAIN, IN ORDER: the penalties sampler; a logit-bias sampler that gives every stop token minus
/// infinity, present only while the minimum length has not been reached; then either the greedy sampler (a
/// temperature of nought or less) or temperature and the truncations in the request's
/// <see cref="TokenSamplerOrder"/>, then the draw. For <see cref="TokenSamplerOrder.Transformers"/> that is
/// <c>penalties, logit-bias, temp, top-k, top-p, min-p, typical, dist</c> - the order transformers 4.57's
/// <c>_get_logits_processor</c> builds its list in (repetition penalty, min-new-tokens, temperature, top-k,
/// top-p, min-p, typical) - and for <see cref="TokenSamplerOrder.Engine"/> it is the public road's order.
/// A sampler whose setting makes it a no-op is skipped, or is the engine's own empty placeholder.
/// </para>
/// <para>
/// HOLDING THE STOP TOKENS BACK is done with a sampler that is REMOVED, not with a mask the loop edits:
/// <see cref="EndStopSuppression"/> takes the logit-bias sampler out of the chain
/// (<c>llama_sampler_chain_remove</c>, which hands ownership back) and frees it, so from then on the chain
/// is exactly the unsuppressed one. Minus infinity is what transformers writes too, and it survives every
/// stage after it: temperature divides it, the truncations sort it last, and the draw's softmax gives it
/// nought.
/// </para>
/// <para>
/// THE PROMPT'S TOKENS reach the penalties sampler, and only it, through <c>llama_sampler_accept</c> on that
/// one sampler: the penalties sampler only knows the tokens it is told about, and accepting the prompt
/// through the whole chain would advance a stateful sampler that has no business seeing it. Every token
/// sampled afterwards is accepted through the chain by <c>llama_sampler_sample</c> itself. With the window
/// at the whole context, which is what -1 asks for, the penalty is then applied once to every DISTINCT token
/// of the prompt and the output so far - transformers' rule exactly, since llama.cpp's
/// <c>logit &lt;= 0 ? logit * p : logit / p</c> and transformers' <c>score &lt; 0 ? score * p : score / p</c>
/// agree at nought.
/// </para>
/// <para>
/// WHERE THE ENGINE AND TRANSFORMERS STILL DIFFER, at the level of rounding: top-k keeps exactly k tokens where
/// transformers keeps every token tied with the k-th, top-p sums probabilities in single precision in
/// descending order where transformers sums them ascending, and the draw is the engine's own generator.
/// None of these changes which distribution is sampled from; the last means a seed reproduces a run of
/// this library on the same build and hardware, never a run of the reference.
/// </para>
/// </remarks>
internal sealed partial class EngineSamplerChain
{
    private int penaltiesIndex = -1;
    private int suppressionIndex = -1;

    /// <summary>Whether the stop tokens are still held back.</summary>
    internal bool SuppressesStopTokens => suppressionIndex >= 0;

    /// <summary>Builds the chain for one token-level request, and feeds it the prompt when it asks for that.</summary>
    /// <param name="vocab">The model's vocabulary.</param>
    /// <param name="request">The request, already validated.</param>
    /// <param name="stopTokens">
    /// Every token that would end the generation - the request's own and, when it asks for them, the
    /// vocabulary's end-of-generation tokens. They are held back while the request's minimum length has not
    /// been reached.
    /// </param>
    /// <param name="contextLength">The context's length, which a repeat window of -1 stands for.</param>
    /// <returns>The chain.</returns>
    /// <exception cref="InferenceException">The engine would not create the chain or one of its samplers.</exception>
    internal static unsafe EngineSamplerChain CreateForTokens(
        IntPtr vocab, TokenGenerationRequest request, IReadOnlyList<int> stopTokens, int contextLength)
    {
        SamplingOptions options = request.Sampling ?? new SamplingOptions();

        IntPtr raw = NativeMethods.llama_sampler_chain_init(NativeDefaults.SamplerChainParams);
        if (raw == IntPtr.Zero)
        {
            throw new InferenceException(EngineLog.Describe("The engine could not create a sampler chain."));
        }

        EngineSamplerChain built = new EngineSamplerChain(new SafeLlamaSamplerHandle(raw));

        try
        {
            int vocabularySize = NativeMethods.llama_vocab_n_tokens(vocab);
            int window = PenaltyWindow(options.RepeatLastN, contextLength);

            if (Penalising(options, window))
            {
                Add(raw, NativeMethods.llama_sampler_init_penalties(
                    vocabularySize,
                    window,
                    options.RepeatPenalty,
                    options.FrequencyPenalty,
                    options.PresencePenalty));
                built.penaltiesIndex = NativeMethods.llama_sampler_chain_n(raw) - 1;
            }

            if (request.MinNewTokens > 0 && stopTokens.Count > 0)
            {
                LlamaLogitBias[] biases = new LlamaLogitBias[stopTokens.Count];
                for (int i = 0; i < biases.Length; i++)
                {
                    biases[i] = new LlamaLogitBias { Token = stopTokens[i], Bias = float.NegativeInfinity };
                }

                fixed (LlamaLogitBias* pointer = biases)
                {
                    Add(raw, NativeMethods.llama_sampler_init_logit_bias(vocabularySize, biases.Length, pointer));
                }

                built.suppressionIndex = NativeMethods.llama_sampler_chain_n(raw) - 1;
            }

            if (options.Temperature <= 0.0f)
            {
                Add(raw, NativeMethods.llama_sampler_init_greedy());
            }
            else if (request.Order == TokenSamplerOrder.Transformers)
            {
                Add(raw, NativeMethods.llama_sampler_init_temp(options.Temperature));
                if (options.TopK > 0) Add(raw, NativeMethods.llama_sampler_init_top_k(options.TopK));
                if (options.TopP < 1.0f) Add(raw, NativeMethods.llama_sampler_init_top_p(options.TopP, 1));
                if (options.MinP > 0.0f) Add(raw, NativeMethods.llama_sampler_init_min_p(options.MinP, 1));
                if (options.TypicalP < 1.0f) Add(raw, NativeMethods.llama_sampler_init_typical(options.TypicalP, 1));
                Add(raw, NativeMethods.llama_sampler_init_dist(options.Seed ?? RandomSeed));
            }
            else
            {
                if (options.TopK > 0) Add(raw, NativeMethods.llama_sampler_init_top_k(options.TopK));
                if (options.TypicalP < 1.0f) Add(raw, NativeMethods.llama_sampler_init_typical(options.TypicalP, 1));
                if (options.TopP < 1.0f) Add(raw, NativeMethods.llama_sampler_init_top_p(options.TopP, 1));
                if (options.MinP > 0.0f) Add(raw, NativeMethods.llama_sampler_init_min_p(options.MinP, 1));
                Add(raw, NativeMethods.llama_sampler_init_temp(options.Temperature));
                Add(raw, NativeMethods.llama_sampler_init_dist(options.Seed ?? RandomSeed));
            }

            if (request.PenalizePrompt && built.penaltiesIndex >= 0)
            {
                IntPtr penalties = NativeMethods.llama_sampler_chain_get(raw, built.penaltiesIndex);
                foreach (int token in request.PromptTokens)
                {
                    NativeMethods.llama_sampler_accept(penalties, token);
                }
            }

            return built;
        }
        catch (Exception)
        {
            built.Dispose();
            throw;
        }
    }

    /// <summary>
    /// Stops holding the stop tokens back: the logit-bias sampler is taken out of the chain and freed. Does
    /// nothing when there is none, or when it has already gone.
    /// </summary>
    internal void EndStopSuppression()
    {
        if (suppressionIndex < 0) return;

        IntPtr removed = NativeMethods.llama_sampler_chain_remove(Handle(), suppressionIndex);
        suppressionIndex = -1;

        // The chain handed ownership back, so the sampler is this call's to free; nothing comes after the
        // penalties in the index this class keeps, so that index is still right.
        if (removed != IntPtr.Zero) NativeMethods.llama_sampler_free(removed);
    }

    /// <summary>The name of every sampler in the chain, in the order they run. The engine's own names.</summary>
    /// <returns>The names; a sampler that does nothing is named with a leading '?'.</returns>
    internal unsafe IReadOnlyList<string> SamplerNames()
    {
        IntPtr handle = Handle();
        int count = NativeMethods.llama_sampler_chain_n(handle);
        List<string> names = new List<string>(count);

        for (int i = 0; i < count; i++)
        {
            byte* name = NativeMethods.llama_sampler_name(NativeMethods.llama_sampler_chain_get(handle, i));
            names.Add(name == null ? string.Empty : NativeLibraryLoader.ReadUtf8(name) ?? string.Empty);
        }

        return names;
    }
}
