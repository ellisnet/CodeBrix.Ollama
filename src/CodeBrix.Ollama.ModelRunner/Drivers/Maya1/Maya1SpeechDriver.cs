using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Threading;
using System.Threading.Tasks;

namespace CodeBrix.Ollama.ModelRunner; //was previously: maya-research/maya1 README.md@b1b9b38 (the reference inference, L442-631);

/// <summary>
/// Maya1 behind <see cref="ISpeechModel"/>: the GGUF language model that writes audio codes, and the SNAC
/// decoder that turns them into a waveform.
/// </summary>
/// <remarks>
/// <para>
/// ONE SYNTHESIS, IN ORDER. The request is checked and a seed settled. The description and the text are
/// formatted and tokenized, and framed into the prompt (<see cref="Maya1Prompt"/>). The language model
/// generates under the card's settings (<see cref="Maya1Settings"/>) until it writes end-of-speech or reaches
/// its limit. The generated ids are unpacked into three levels of codes (<see cref="Maya1Frames"/>). The SNAC
/// decoder turns them into samples, with its noise drawn from the same seed. The first
/// <see cref="WarmupSamples"/> samples are dropped, which is what the card's batch path does; one frame of
/// audio is all a single frame makes, and it is then kept whole, because the card trims only a longer one.
/// </para>
/// <para>
/// ONE AT A TIME, refused rather than queued, and checked before anything is done, so a refused call leaves
/// the one in progress untouched.
/// </para>
/// </remarks>
internal sealed class Maya1SpeechDriver : ISpeechModel
{
    /// <summary>The samples the card's batch path drops from the front of the decoded audio.</summary>
    internal const int WarmupSamples = 2048;

    /// <summary>The language Maya1 speaks.</summary>
    internal const string Language = "en";

    private readonly RunningModel model;
    private readonly SnacDecoder codec;
    private readonly Maya1Options options;
    private int busy;
    private int disposed;

    private Maya1SpeechDriver(RunningModel model, SnacDecoder codec, Maya1Options options)
    {
        this.model = model;
        this.codec = codec;
        this.options = options;

        Metadata = new SpeechModelMetadata(
            Maya1SpeechModel.Kind,
            Maya1SpeechModel.SampleRate,
            1,
            true,
            SpeechLanguage.Only(Language),
            Maya1Vocabulary.Tags);
    }

    /// <inheritdoc />
    public SpeechModelMetadata Metadata { get; }

    /// <summary>Loads both pieces and checks that they are Maya1 and the codec it writes for.</summary>
    /// <param name="modelPath">The GGUF file.</param>
    /// <param name="loadCodec">Loads the codec, honouring the token it is given.</param>
    /// <param name="options">The options, already copied and checked.</param>
    /// <param name="cancellationToken">A token to cancel the load.</param>
    /// <returns>The model.</returns>
    /// <exception cref="ModelLoadException">Either piece is missing or is not what Maya1 needs.</exception>
    internal static async Task<ISpeechModel> LoadAsync(
        string modelPath,
        Func<CancellationToken, Task<SnacDecoder>> loadCodec,
        Maya1Options options,
        CancellationToken cancellationToken)
    {
        // The codec first: it is small and quick to refuse, and a wrong bundle is better found before gigabytes
        // of weights have been mapped.
        SnacDecoder codec = await loadCodec(cancellationToken).ConfigureAwait(false);
        RunningModel model = null;

        try
        {
            RequireCodec(codec.Bundle);

            IRunningModel loaded = await ModelEngine.LoadAsync(ModelOptions(modelPath, options), cancellationToken)
                .ConfigureAwait(false);
            model = (RunningModel)loaded;

            await RequireVocabularyAsync(model, cancellationToken).ConfigureAwait(false);
            return new Maya1SpeechDriver(model, codec, options);
        }
        catch
        {
            if (model != null) await model.DisposeAsync().ConfigureAwait(false);
            await codec.DisposeAsync().ConfigureAwait(false);
            throw;
        }
    }

    /// <inheritdoc />
    public async Task<SpeechResult> SynthesizeAsync(SpeechRequest request, CancellationToken cancellationToken = default)
    {
        if (request == null) throw new ArgumentNullException(nameof(request));
        ThrowIfDisposed();

        if (string.IsNullOrEmpty(request.Text))
        {
            throw new ArgumentException("There is no text to speak.", nameof(SpeechRequest.Text));
        }

        SpeechLanguage.Require(request.Language, Metadata);
        Maya1Settings settings = Maya1Settings.Resolve(request.Options);
        string description = string.IsNullOrWhiteSpace(request.VoiceDescription)
            ? options.DefaultVoiceDescription
            : request.VoiceDescription;

        if (Interlocked.CompareExchange(ref busy, 1, 0) != 0)
        {
            throw new InferenceException(
                "This Maya1 model is already synthesizing. A second synthesis is refused rather than queued; await "
                + "the first, or load another instance to synthesize concurrently.");
        }

        try
        {
            Stopwatch total = Stopwatch.StartNew();
            uint seed = SpeechSeed.Resolve(request.Seed);

            int[] prompt = await BuildPromptAsync(description, request.Text, cancellationToken).ConfigureAwait(false);
            if (prompt.Length + settings.MaxNewTokens > model.ContextLength)
            {
                throw new ArgumentException(
                    $"The prompt is {prompt.Length} tokens, and with up to {settings.MaxNewTokens} new tokens it needs a "
                    + $"context of {prompt.Length + settings.MaxNewTokens}; this model was loaded with {model.ContextLength}. "
                    + $"Shorten the text, lower {nameof(SpeechGenerationOptions.MaxNewTokens)}, or load with a larger "
                    + $"{nameof(Maya1Options.ContextSize)}.",
                    nameof(request));
            }

            TokenGenerationResult generation = await model
                .GenerateTokensToEndAsync(settings.ToRequest(prompt, seed), cancellationToken)
                .ConfigureAwait(false);

            Maya1Frames frames = Maya1Frames.Unpack(generation.Tokens);
            if (frames.FrameCount == 0)
            {
                throw new InferenceException(
                    $"Maya1 produced no audio: it generated {generation.Tokens.Count} tokens ({generation.FinishReason}), "
                    + $"{frames.DiscardedTokens} of them not audio codes or not a whole frame, and a frame needs "
                    + $"{Maya1Vocabulary.TokensPerFrame} audio codes. Seed {seed}. Try another seed, or check that the "
                    + "text and voice description are ordinary English prose.");
            }

            Stopwatch decode = Stopwatch.StartNew();
            float[] audio = await codec.DecodeAsync(frames.Levels, seed, cancellationToken).ConfigureAwait(false);
            decode.Stop();

            float[] samples = Trim(audio);
            total.Stop();

            GenerationStatistics generated = generation.Statistics ?? new GenerationStatistics();
            return new SpeechResult(samples, Maya1SpeechModel.SampleRate, 1, seed, generation.FinishReason,
                new SpeechStatistics
                {
                    PromptTokens = generated.PromptTokens,
                    GeneratedTokens = generated.GeneratedTokens,
                    AudioTokens = frames.AudioTokens,
                    DiscardedTokens = frames.DiscardedTokens,
                    CodecFrames = frames.FrameCount,
                    PromptDuration = generated.PromptDuration,
                    GenerationDuration = generated.GenerationDuration,
                    DecodeDuration = decode.Elapsed,
                    TotalDuration = total.Elapsed,
                });
        }
        finally
        {
            Volatile.Write(ref busy, 0);
        }
    }

    /// <summary>The decoded audio with the card's warm-up samples dropped from the front, when there are more than that.</summary>
    /// <param name="audio">The decoder's output.</param>
    /// <returns>The samples to return.</returns>
    internal static float[] Trim(float[] audio)
    {
        if (audio.Length <= WarmupSamples) return audio;

        float[] trimmed = new float[audio.Length - WarmupSamples];
        Array.Copy(audio, WarmupSamples, trimmed, 0, trimmed.Length);
        return trimmed;
    }

    /// <summary>Holds a codec bundle to the one Maya1 writes codes for: SNAC at 24 kHz.</summary>
    /// <param name="bundle">The bundle.</param>
    /// <exception cref="ModelLoadException">It is another codec, or another configuration of SNAC.</exception>
    internal static void RequireCodec(SnacDecoderBundle bundle)
    {
        List<string> problems = new List<string>();

        if (bundle.SamplingRate != Maya1SpeechModel.SampleRate) problems.Add($"its sample rate is {bundle.SamplingRate}, not 24000");
        if (bundle.CodebookSize != Maya1Vocabulary.CodebookSize) problems.Add($"its codebooks hold {bundle.CodebookSize} codes, not 4096");
        if (bundle.AudioPerT0 != Maya1Vocabulary.SamplesPerFrame) problems.Add($"it writes {bundle.AudioPerT0} samples per frame, not {Maya1Vocabulary.SamplesPerFrame}");

        long[] lengths = { 1, 2, 4 };
        if (bundle.Codes.Count != lengths.Length)
        {
            problems.Add($"it takes {bundle.Codes.Count} levels of codes, not 3");
        }
        else
        {
            for (int q = 0; q < lengths.Length; q++)
            {
                SnacDecoderInput input = bundle.Codes[q];
                if (input.LengthPerT0 != lengths[q]) problems.Add($"level {q} has {input.LengthPerT0} codes per frame, not {lengths[q]}");
                if (input.Minimum != 0 || input.Maximum != Maya1Vocabulary.CodebookSize - 1)
                {
                    problems.Add($"level {q} takes codes {input.Minimum} to {input.Maximum}, not 0 to 4095");
                }
            }
        }

        if (problems.Count == 0) return;

        throw new ModelLoadException(
            "The codec bundle is not the 24 kHz SNAC decoder (hubertsiuzdak/snac_24khz) that Maya1 writes codes for: "
            + string.Join("; ", problems) + ".");
    }

    /// <summary>
    /// Holds a loaded GGUF to Maya1's vocabulary: its size, and three of its tokens where the card puts them -
    /// start of the human turn and end of speech, which are added tokens the tokenizer always splits out, and an
    /// expressive tag, which it splits out only with special-token parsing on.
    /// </summary>
    /// <param name="model">The loaded model.</param>
    /// <param name="cancellationToken">A token to cancel the check.</param>
    /// <exception cref="ModelLoadException">It is not Maya1's vocabulary, or the file carries no tokenizer.</exception>
    private static async Task RequireVocabularyAsync(RunningModel model, CancellationToken cancellationToken)
    {
        if (model.Details.VocabularySize != Maya1Vocabulary.Size)
        {
            throw new ModelLoadException(
                $"'{model.Details.Path}' is not Maya1: its vocabulary has {model.Details.VocabularySize} tokens, not "
                + $"{Maya1Vocabulary.Size}.");
        }

        (string Text, int Id)[] probes =
        {
            ("<custom_token_3>", Maya1Vocabulary.StartOfHuman),
            ("<custom_token_2>", Maya1Vocabulary.EndOfSpeech),
            ("<laugh_harder>", Maya1Vocabulary.FirstTag + 12),
        };

        foreach ((string text, int id) in probes)
        {
            IReadOnlyList<int> tokens;
            try
            {
                tokens = await model.TokenizeAsync(text, false, true, cancellationToken).ConfigureAwait(false);
            }
            catch (InferenceException exception)
            {
                throw new ModelLoadException($"'{model.Details.Path}' cannot be Maya1: {exception.Message}", exception);
            }

            if (tokens.Count != 1 || tokens[0] != id)
            {
                throw new ModelLoadException(
                    $"'{model.Details.Path}' is not Maya1: its tokenizer reads '{text}' as [{string.Join(", ", tokens)}], "
                    + $"and Maya1's reads it as [{id}].");
            }
        }
    }

    private static ModelRunnerOptions ModelOptions(string modelPath, Maya1Options options)
    {
        return new ModelRunnerOptions
        {
            ModelPath = modelPath,
            ContextSize = options.ContextSize,
            GpuLayers = options.GpuLayers,
            Threads = options.Threads,
            BatchThreads = options.BatchThreads,
            MaxThreads = options.MaxThreads,
            LoadMode = options.LoadMode,
        };
    }

    private async Task<int[]> BuildPromptAsync(string description, string text, CancellationToken cancellationToken)
    {
        string segment = Maya1Prompt.FormatSegment(description, text);
        IReadOnlyList<int> tokens = await model.TokenizeAsync(segment, false, true, cancellationToken).ConfigureAwait(false);

        // The message for a refused control token names it as text, which only the vocabulary can say.
        foreach (int token in tokens)
        {
            if (token < Maya1Vocabulary.FirstSpecial || Maya1Vocabulary.IsTag(token)) continue;

            string spelled = await model.DetokenizeAsync(new[] { token }, true, cancellationToken).ConfigureAwait(false);
            return Maya1Prompt.Frame(tokens, options.PrependExtraBos, _ => spelled);
        }

        return Maya1Prompt.Frame(tokens, options.PrependExtraBos);
    }

    /// <summary>Unloads the language model and the codec.</summary>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref disposed, 1) != 0) return;

        model.Dispose();
        codec.Dispose();
    }

    /// <summary>Unloads the language model and the codec.</summary>
    /// <returns>A task that completes when both are unloaded.</returns>
    public async ValueTask DisposeAsync()
    {
        if (Interlocked.Exchange(ref disposed, 1) != 0) return;

        await model.DisposeAsync().ConfigureAwait(false);
        await codec.DisposeAsync().ConfigureAwait(false);
    }

    private void ThrowIfDisposed()
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref disposed) != 0, this);
    }
}
