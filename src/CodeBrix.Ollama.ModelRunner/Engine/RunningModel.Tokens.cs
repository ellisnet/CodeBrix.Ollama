using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Threading;
using System.Threading.Tasks;

namespace CodeBrix.Ollama.ModelRunner;

/// <summary>
/// The token-level half of the engine: a generation that goes in as token ids and comes out as token ids, for
/// the drivers inside this assembly whose model writes something other than text. See
/// <see cref="TokenGenerationRequest"/> for what it controls and why it is not on the public contract.
/// </summary>
/// <remarks>
/// <para>
/// IT SHARES EVERYTHING THAT MATTERS with the text loop beside it: the same request gate, so a token
/// generation and a text generation refuse each other exactly as two text generations do; the same prompt
/// evaluation and prefix cache; the same single-token advance; the same abort flag, so a cancelled token stops
/// a long prompt evaluation part way; and the same <c>activeChain</c> slot, so a disposal in the middle of a
/// request frees its sampler chain on the worker thread. What it does NOT share is everything about text -
/// no UTF-8 assembly, no stop strings, no grammar and no detokenizing, because none of the tokens is text.
/// </para>
/// <para>
/// WHAT ENDS IT is decided here and not by the vocabulary alone: the request's own stop tokens, and the
/// vocabulary's end-of-generation tokens only when the request says so. A speech model's language model
/// commonly marks its text with the very token its vocabulary calls end-of-generation, and must not stop
/// there.
/// </para>
/// </remarks>
internal sealed partial class RunningModel
{
    private int[] endOfGenerationTokens;

    /// <summary>Streams a token-level generation.</summary>
    /// <param name="request">What to generate and how.</param>
    /// <param name="cancellationToken">A token to cancel the generation, honoured between tokens and inside a prompt evaluation.</param>
    /// <returns>One update per sampled token, then a final update with the reason and the statistics.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="request"/> is <see langword="null"/>.</exception>
    /// <exception cref="ArgumentException">The request is not valid; see <see cref="TokenGenerationRequest.Validate"/>.</exception>
    internal IAsyncEnumerable<TokenGenerationUpdate> GenerateTokensAsync(
        TokenGenerationRequest request, CancellationToken cancellationToken = default)
    {
        if (request == null) throw new ArgumentNullException(nameof(request));
        request.Validate();
        ThrowIfDisposed();

        // A copy, so that a caller who changes the list while the request runs changes nothing.
        int[] prompt = new int[request.PromptTokens.Count];
        for (int i = 0; i < prompt.Length; i++) prompt[i] = request.PromptTokens[i];

        EngineRequestScope scope = BeginStream();
        return ExclusiveGenerationAsync(scope, DecodeTokensAsync(prompt, request, cancellationToken), cancellationToken);
    }

    /// <summary>Runs a token-level generation to its end and collects it.</summary>
    /// <param name="request">What to generate and how.</param>
    /// <param name="cancellationToken">A token to cancel the generation.</param>
    /// <returns>The tokens, the stop token, the reason and the statistics.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="request"/> is <see langword="null"/>.</exception>
    /// <exception cref="ArgumentException">The request is not valid.</exception>
    /// <exception cref="InferenceException">The model is already in use, or a decode failed.</exception>
    internal async Task<TokenGenerationResult> GenerateTokensToEndAsync(
        TokenGenerationRequest request, CancellationToken cancellationToken = default)
    {
        List<int> tokens = new List<int>();
        TokenGenerationUpdate last = null;

        await foreach (TokenGenerationUpdate update in
            GenerateTokensAsync(request, cancellationToken).ConfigureAwait(false))
        {
            if (update.IsFinal)
            {
                last = update;
                continue;
            }

            tokens.Add(update.Token);
        }

        return new TokenGenerationResult
        {
            Tokens = tokens,
            StopToken = last?.StopToken ?? -1,
            FinishReason = last?.FinishReason ?? FinishReason.None,
            Statistics = last?.Statistics,
        };
    }

    /// <summary>
    /// Builds the sampler chain a request would run under and reports the engine's name for each sampler in
    /// it, in order, without generating anything. The hook the tests hold the chain's composition to.
    /// </summary>
    /// <param name="request">The request.</param>
    /// <param name="cancellationToken">A token to cancel the operation.</param>
    /// <returns>The samplers' names.</returns>
    internal Task<IReadOnlyList<string>> DescribeTokenSamplersAsync(
        TokenGenerationRequest request, CancellationToken cancellationToken = default)
    {
        if (request == null) throw new ArgumentNullException(nameof(request));
        request.Validate();
        ThrowIfDisposed();

        return worker.RunAsync<IReadOnlyList<string>>(() =>
        {
            cancellationToken.ThrowIfCancellationRequested();
            using EngineSamplerChain chain = EngineSamplerChain.CreateForTokens(
                vocab, request, StopTokensOnWorker(request), contextLength);
            return chain.SamplerNames();
        });
    }

    private async IAsyncEnumerable<TokenGenerationUpdate> DecodeTokensAsync(
        int[] prompt,
        TokenGenerationRequest request,
        [EnumeratorCancellation] CancellationToken cancellationToken)
    {
        Stopwatch total = Stopwatch.StartNew();
        Stopwatch clock = new Stopwatch();

        // As in the text loop: cleared at the start of the operation and never at its end.
        abort.Reset();
        EngineSamplerChain chain = null;

        using (cancellationToken.Register(RaiseAbort))
        {
            try
            {
                int[] stopTokens = await worker
                    .RunAsync(() => CheckTokensOnWorker(prompt, request))
                    .ConfigureAwait(false);
                HashSet<int> stops = new HashSet<int>(stopTokens);

                clock.Restart();
                int cached = await worker.RunAsync(() =>
                {
                    if (!request.ReusePromptCache)
                    {
                        ThrowIfDisposed();
                        ClearMemoryOnWorker();
                    }

                    return EvaluatePromptOnWorker(prompt, cancellationToken);
                }).ConfigureAwait(false);
                clock.Stop();

                TimeSpan promptDuration = clock.Elapsed;

                chain = await worker
                    .RunAsync(() => EngineSamplerChain.CreateForTokens(vocab, request, stopTokens, contextLength))
                    .ConfigureAwait(false);

                Interlocked.Exchange(ref activeChain, chain);

                EngineSamplerChain current = chain;
                int generated = 0;
                int stopToken = -1;
                FinishReason reason;
                clock.Restart();

                while (true)
                {
                    int count = generated;
                    int token = await worker
                        .RunAsync(() => SampleTokenOnWorker(current, count, request.MinNewTokens, cancellationToken))
                        .ConfigureAwait(false);

                    if (stops.Contains(token))
                    {
                        reason = FinishReason.Stop;
                        stopToken = token;
                        break;
                    }

                    generated++;
                    yield return new TokenGenerationUpdate { Token = token };

                    if (generated >= request.MaxNewTokens)
                    {
                        reason = FinishReason.Length;
                        break;
                    }

                    bool advanced = await worker
                        .RunAsync(() => AdvanceOnWorker(token, cancellationToken))
                        .ConfigureAwait(false);

                    if (!advanced)
                    {
                        reason = FinishReason.ContextFull;
                        break;
                    }
                }

                clock.Stop();
                total.Stop();

                yield return new TokenGenerationUpdate
                {
                    IsFinal = true,
                    FinishReason = reason,
                    StopToken = stopToken,
                    Statistics = new GenerationStatistics
                    {
                        PromptTokens = prompt.Length,
                        CachedPromptTokens = cached,
                        GeneratedTokens = generated,
                        PromptDuration = promptDuration,
                        GenerationDuration = clock.Elapsed,
                        TotalDuration = total.Elapsed,
                    },
                };
            }
            finally
            {
                EngineSamplerChain built = Interlocked.Exchange(ref activeChain, null);
                if (built != null)
                {
                    try
                    {
                        await worker.RunAsync(built.Dispose).ConfigureAwait(false);
                    }
                    catch (ObjectDisposedException)
                    {
                        // As in the text loop: the worker has gone with the model, and nothing else can be
                        // holding the chain.
                        built.Dispose();
                    }
                }
            }
        }
    }

    /// <summary>
    /// Holds the prompt and the stop tokens to the vocabulary, and works out every token that ends this
    /// request.
    /// </summary>
    /// <param name="prompt">The prompt.</param>
    /// <param name="request">The request.</param>
    /// <returns>The stop tokens, without repeats.</returns>
    /// <exception cref="ArgumentOutOfRangeException">A prompt or stop token is not in the vocabulary.</exception>
    private int[] CheckTokensOnWorker(int[] prompt, TokenGenerationRequest request)
    {
        ThrowIfDisposed();

        // The engine would refuse an out-of-range prompt token too, but only as "invalid input" from the
        // decode; and a stop token outside the vocabulary would simply never be sampled.
        int size = NativeMethods.llama_vocab_n_tokens(vocab);
        foreach (int token in prompt)
        {
            if (token >= size)
            {
                throw new ArgumentOutOfRangeException(nameof(TokenGenerationRequest.PromptTokens), token,
                    $"The prompt holds a token id outside this model's vocabulary of {size}.");
            }
        }

        foreach (int token in request.StopTokens)
        {
            if (token >= size)
            {
                throw new ArgumentOutOfRangeException(nameof(TokenGenerationRequest.StopTokens), token,
                    $"A stop token is outside this model's vocabulary of {size}.");
            }
        }

        return StopTokensOnWorker(request);
    }

    /// <summary>The tokens that end a request: its own, and the vocabulary's end-of-generation tokens when it asks for them.</summary>
    /// <param name="request">The request.</param>
    /// <returns>The tokens, each once, in ascending order.</returns>
    private int[] StopTokensOnWorker(TokenGenerationRequest request)
    {
        SortedSet<int> stops = new SortedSet<int>(request.StopTokens);

        if (request.StopOnEndOfGeneration)
        {
            foreach (int token in EndOfGenerationTokensOnWorker()) stops.Add(token);
        }

        int[] result = new int[stops.Count];
        stops.CopyTo(result);
        return result;
    }

    /// <summary>
    /// Every token the vocabulary calls end-of-generation, found once by asking the engine about every id and
    /// kept: the engine has no call that lists them, and holding them back for a minimum length needs the list.
    /// </summary>
    /// <returns>The tokens, in ascending order.</returns>
    private int[] EndOfGenerationTokensOnWorker()
    {
        int[] known = endOfGenerationTokens;
        if (known != null) return known;

        List<int> found = new List<int>();
        int size = NativeMethods.llama_vocab_n_tokens(vocab);
        for (int token = 0; token < size; token++)
        {
            if (NativeMethods.llama_vocab_is_eog(vocab, token)) found.Add(token);
        }

        known = found.ToArray();
        endOfGenerationTokens = known;
        return known;
    }

    private int SampleTokenOnWorker(EngineSamplerChain chain, int generated, int minimum, CancellationToken cancellationToken)
    {
        // As in the text loop, every step asks again, because a disposal queues its release behind whatever
        // is already queued.
        ThrowIfDisposed();
        cancellationToken.ThrowIfCancellationRequested();

        if (generated >= minimum && chain.SuppressesStopTokens) chain.EndStopSuppression();

        return NativeMethods.llama_sampler_sample(chain.Handle(), context, -1);
    }
}
