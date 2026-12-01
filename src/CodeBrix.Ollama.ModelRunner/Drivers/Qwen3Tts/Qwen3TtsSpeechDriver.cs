using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Threading;
using System.Threading.Tasks;

namespace CodeBrix.Ollama.ModelRunner; //was previously: QwenLM/Qwen3-TTS modeling_qwen3_tts.py@022e286 (generate L2022-2290, talker forward L1636-1744) and ggml-org/llama.cpp tools/mtmd/mtmd-helper-gen.cpp@b12891 qwen3tts_gen_audio_pipeline (L198-596);

/// <summary>
/// Qwen3-TTS behind <see cref="ISpeechModel"/>: the talker GGUF on the engine, the projector on libmtmd, and
/// the reference's VoiceDesign loop between them.
/// </summary>
/// <remarks>
/// <para>
/// ONE SYNTHESIS, IN ORDER. The request is checked and a seed settled. The description and the text are
/// formatted, tokenized and laid out as the reference's prompt rows (<see cref="Qwen3TtsPrompt"/>); each row is
/// the sum of two rows of the talker's token-embedding table, read with <c>llama_model_get_tok_embd_rows</c>.
/// The rows are decoded with one position per section of the talker's interleaved M-RoPE (all four equal),
/// logits on the last. Then, per frame: the talker's first code is sampled here (<see cref="Qwen3TtsSampler"/>);
/// end-of-speech ends the loop; otherwise libmtmd's GEN_CODE step runs the code predictor over the talker's
/// final-norm hidden state and that code, giving the frame's sixteen codes and the sum of their embeddings;
/// the sum plus the <c>tts_pad</c> row is decoded as the talker's next position. Every 72 frames, and once at
/// the end for the rest, libmtmd's GEN_WAV step turns the frames into samples, 1,920 per frame.
/// </para>
/// <para>
/// THE SAME LOOP AS UPSTREAM'S HELPER, minus what the helper cannot do: its prompt has no description and no
/// automatic language, its talker is sampled by llama-tts's common sampler (min-p 0.05, no minimum, no
/// suppression), and it copies the whole embedding table to host memory. The code predictor's temperature is
/// applied on the projector's graph by llama-native-tools patch 002.
/// </para>
/// <para>
/// ONE AT A TIME, refused rather than queued, and checked before anything is done, so a refused call leaves
/// the one in progress untouched. Cancelling stops at the next frame, or inside a prompt decode.
/// </para>
/// </remarks>
internal sealed class Qwen3TtsSpeechDriver : ISpeechModel
{
    /// <summary>The frames code2wav decodes in one call: its sliding window (upstream's <c>window_frames</c>).</summary>
    internal const int WindowFrames = 72;

    /// <summary>The architecture name of a Qwen3-TTS talker GGUF.</summary>
    internal const string Architecture = "qwen3tts";

    private readonly RunningModel model;
    private readonly Qwen3TtsNative native;
    private readonly Qwen3TtsVocabulary vocabulary;
    private readonly Qwen3TtsOptions options;
    private readonly float[] padRow;
    private readonly int width;
    private int busy;
    private int disposed;

    private Qwen3TtsSpeechDriver(
        RunningModel model, Qwen3TtsNative native, Qwen3TtsVocabulary vocabulary, Qwen3TtsOptions options,
        Qwen3TtsVariant variant, float[] padRow)
    {
        this.model = model;
        this.native = native;
        this.vocabulary = vocabulary;
        this.options = options;
        this.padRow = padRow;
        width = padRow.Length;
        Variant = variant;

        Metadata = new SpeechModelMetadata(
            Qwen3TtsSpeechModel.Kind,
            Qwen3TtsSpeechModel.SampleRate,
            1,
            variant == Qwen3TtsVariant.VoiceDesign,
            Qwen3TtsLanguages.Tags(vocabulary.Languages),
            Array.Empty<string>());
    }

    /// <inheritdoc />
    public SpeechModelMetadata Metadata { get; }

    /// <summary>Which checkpoint this is.</summary>
    internal Qwen3TtsVariant Variant { get; }

    /// <summary>Loads both files and checks that they are a Qwen3-TTS pair this driver runs.</summary>
    /// <param name="modelPath">The talker GGUF.</param>
    /// <param name="projectorPath">The projector GGUF.</param>
    /// <param name="options">The options, already copied and checked.</param>
    /// <param name="cancellationToken">A token to cancel the load.</param>
    /// <returns>The model.</returns>
    /// <exception cref="ModelLoadException">Either file is missing or is not what Qwen3-TTS needs.</exception>
    internal static async Task<ISpeechModel> LoadAsync(
        string modelPath, string projectorPath, Qwen3TtsOptions options, CancellationToken cancellationToken)
    {
        // The projector is checked for existence first: the talker is gigabytes of weights to map for nothing.
        if (!File.Exists(projectorPath))
        {
            throw new ModelLoadException($"There is no Qwen3-TTS projector file at '{projectorPath}'.");
        }

        IRunningModel loaded = await ModelEngine.LoadAsync(ModelOptions(modelPath, options), cancellationToken)
            .ConfigureAwait(false);
        RunningModel model = (RunningModel)loaded;

        try
        {
            if (!string.Equals(model.Details.Architecture, Architecture, StringComparison.Ordinal))
            {
                throw new ModelLoadException(
                    $"'{modelPath}' is not a Qwen3-TTS talker: its architecture is '{model.Details.Architecture}', "
                    + $"not '{Architecture}'.");
            }

            cancellationToken.ThrowIfCancellationRequested();
            NativeLog.InstallMultimodal();

            SetUp setUp = await model
                .SetUpOnWorkerAsync(handles => SetUpOnWorker(model, handles, modelPath, projectorPath, options))
                .ConfigureAwait(false);

            Qwen3TtsVariant variant = Qwen3TtsVariants.Detect(
                setUp.HasSpeakerEncoder, setUp.Vocabulary.HasSpeakers, model.Details.Metadata, modelPath);

            return new Qwen3TtsSpeechDriver(model, setUp.Native, setUp.Vocabulary, options, variant, setUp.PadRow);
        }
        catch
        {
            // Disposing the running model also releases whatever SetUpOnWorker attached to it.
            await model.DisposeAsync().ConfigureAwait(false);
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

        Qwen3TtsSettings settings = Qwen3TtsSettings.Resolve(request.Options);
        int? language = Qwen3TtsLanguages.Select(request.Language, vocabulary.Languages, Metadata);
        string description = Variant == Qwen3TtsVariant.VoiceDesign
            ? (string.IsNullOrEmpty(request.VoiceDescription) ? options.DefaultVoiceDescription : request.VoiceDescription)
            : null;

        if (Interlocked.CompareExchange(ref busy, 1, 0) != 0)
        {
            throw new InferenceException(
                "This Qwen3-TTS model is already synthesizing. A second synthesis is refused rather than queued; await "
                + "the first, or load another instance to synthesize concurrently.");
        }

        try
        {
            Stopwatch total = Stopwatch.StartNew();
            uint seed = SpeechSeed.Resolve(request.Seed);

            Qwen3TtsRow[] rows = await BuildPromptAsync(description, request.Text, language, cancellationToken)
                .ConfigureAwait(false);
            if (rows.Length + settings.MaxNewTokens > model.ContextLength)
            {
                throw new ArgumentException(
                    $"The prompt is {rows.Length} rows, and with up to {settings.MaxNewTokens} frames it needs a context of "
                    + $"{rows.Length + settings.MaxNewTokens}; this model was loaded with {model.ContextLength}. Shorten the "
                    + $"text or the voice description, lower {nameof(SpeechGenerationOptions.MaxNewTokens)}, or load with a "
                    + $"larger {nameof(Qwen3TtsOptions.ContextSize)}.",
                    nameof(request));
            }

            Synthesis synthesis = new Synthesis(rows, settings, seed);
            await model.RunExclusiveAsync(() => GenerateAsync(synthesis, cancellationToken), cancellationToken)
                .ConfigureAwait(false);

            if (synthesis.Frames == 0)
            {
                throw new InferenceException(
                    $"Qwen3-TTS produced no audio: the talker ended the speech before its first frame. Seed {seed}. Try "
                    + $"another seed, or raise {nameof(SpeechGenerationOptions.MinNewTokens)}.");
            }

            float[] samples = synthesis.Samples();
            total.Stop();

            return new SpeechResult(samples, Qwen3TtsSpeechModel.SampleRate, 1, seed, synthesis.Reason,
                new SpeechStatistics
                {
                    PromptTokens = rows.Length,
                    GeneratedTokens = synthesis.Frames,
                    AudioTokens = synthesis.Frames,
                    DiscardedTokens = 0,
                    CodecFrames = synthesis.Frames,
                    PromptDuration = synthesis.PromptDuration,
                    GenerationDuration = synthesis.GenerationDuration,
                    DecodeDuration = synthesis.DecodeDuration,
                    TotalDuration = total.Elapsed,
                });
        }
        finally
        {
            Volatile.Write(ref busy, 0);
        }
    }

    /// <summary>Unloads the talker and, before it, the projector.</summary>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref disposed, 1) != 0) return;
        model.Dispose();
    }

    /// <summary>Unloads the talker and, before it, the projector.</summary>
    /// <returns>A task that completes when both are unloaded.</returns>
    public async ValueTask DisposeAsync()
    {
        if (Interlocked.Exchange(ref disposed, 1) != 0) return;
        await model.DisposeAsync().ConfigureAwait(false);
    }

    private static ModelRunnerOptions ModelOptions(string modelPath, Qwen3TtsOptions options)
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

            // The talker's final-norm hidden state is the code predictor's input, as llama-tts sets
            // params.embedding; per position, not pooled.
            EmbeddingsMode = true,
            EmbeddingPooling = EmbeddingPooling.None,
        };
    }

    /// <summary>
    /// On the worker, once: reads the vocabulary, opens the projector against the talker, checks it is
    /// Qwen3-TTS's pipeline, creates the batch and reads the <c>tts_pad</c> row every frame adds.
    /// </summary>
    private static unsafe SetUp SetUpOnWorker(
        RunningModel model, EngineHandles handles, string modelPath, string projectorPath, Qwen3TtsOptions options)
    {
        Qwen3TtsVocabulary vocabulary = Qwen3TtsVocabulary.Resolve(
            ReadSpecialTokens(handles.Vocab), NativeMethods.llama_vocab_n_tokens(handles.Vocab), modelPath);

        int width = NativeMethods.llama_model_n_embd_inp(handles.Model);

        MtmdContextParams parameters = NativeMethods.mtmd_context_params_default();
        parameters.UseGpu = options.GpuLayers == 0 ? (byte)0 : (byte)1;
        parameters.NThreads = ParameterMapper.ResolveThreads(ModelOptions(modelPath, options));
        parameters.PrintTimings = 0;
        parameters.Warmup = 1;

        IntPtr rawContext = NativeMethods.mtmd_init_from_file(projectorPath, handles.Model, parameters);
        if (rawContext == IntPtr.Zero)
        {
            throw new ModelLoadException(EngineLog.Describe(
                $"The engine could not open '{projectorPath}' as a projector for '{modelPath}'. A projector that does not "
                + "belong to this talker (its width must equal the talker's) is the usual cause."));
        }

        SafeMtmdContextHandle context = new SafeMtmdContextHandle(rawContext);
        IntPtr rawBatch = NativeMethods.llama_batch_ext_init(handles.Context);
        if (rawBatch == IntPtr.Zero)
        {
            context.Dispose();
            throw new ModelLoadException(EngineLog.Describe("The engine would not create a batch for the talker."));
        }

        // From here the model owns them: a failure below disposes the model, and with it these.
        Qwen3TtsNative native = new Qwen3TtsNative(context, new SafeLlamaBatchExtHandle(rawBatch));
        model.AttachOnWorker(native);

        MtmdGenAudioInfo info = NativeMethods.mtmd_gen_audio_get_info(rawContext);
        if (info.Type != MtmdGenAudioType.Qwen3Tts || info.SampleRate != Qwen3TtsSpeechModel.SampleRate || info.NChannels != 1)
        {
            throw new ModelLoadException(
                $"'{projectorPath}' is not a Qwen3-TTS projector: libmtmd runs it as audio pipeline {info.Type} at "
                + $"{info.SampleRate} Hz on {info.NChannels} channel(s), not {MtmdGenAudioType.Qwen3Tts} at "
                + $"{Qwen3TtsSpeechModel.SampleRate} Hz mono.");
        }

        float[] padRow = ReadRows(handles.Model, new[] { vocabulary.TtsPad }, width);
        return new SetUp(native, vocabulary, NativeMethods.mtmd_support_audio(rawContext), padRow);
    }

    /// <summary>
    /// Every token whose text looks like a control token (it begins with '&lt;'), by text. The engine has no
    /// lookup by text; reading only those keeps the scan of 155,008 entries to a few milliseconds.
    /// </summary>
    private static unsafe Dictionary<string, int> ReadSpecialTokens(IntPtr vocab)
    {
        Dictionary<string, int> tokens = new Dictionary<string, int>(StringComparer.Ordinal);
        int size = NativeMethods.llama_vocab_n_tokens(vocab);

        for (int token = 0; token < size; token++)
        {
            byte* text = NativeMethods.llama_vocab_get_text(vocab, token);
            if (text == null || text[0] != (byte)'<') continue;

            string value = NativeLibraryLoader.ReadUtf8(text);
            if (value != null) tokens.TryAdd(value, token);
        }

        return tokens;
    }

    /// <summary>Reads rows of the talker's token-embedding table, dequantized to F32.</summary>
    private static unsafe float[] ReadRows(IntPtr model, int[] tokens, int width)
    {
        float[] rows = new float[tokens.Length * width];
        uint written;

        fixed (int* ids = tokens)
        fixed (float* output = rows)
        {
            written = NativeMethods.llama_model_get_tok_embd_rows(model, ids, (uint)tokens.Length, output);
        }

        if (written != (uint)rows.Length)
        {
            throw new InferenceException(EngineLog.Describe(
                $"The engine returned {written} of the {rows.Length} floats of {tokens.Length} token-embedding rows."));
        }

        return rows;
    }

    private async Task<Qwen3TtsRow[]> BuildPromptAsync(
        string description, string text, int? language, CancellationToken cancellationToken)
    {
        IReadOnlyList<int> textTokens = await model
            .TokenizeAsync(Qwen3TtsPrompt.FormatText(text), false, true, cancellationToken).ConfigureAwait(false);

        IReadOnlyList<int> descriptionTokens = null;
        if (!string.IsNullOrEmpty(description))
        {
            descriptionTokens = await model
                .TokenizeAsync(Qwen3TtsPrompt.FormatDescription(description), false, true, cancellationToken)
                .ConfigureAwait(false);
        }

        // The message for a refused control token names it as text, which only the vocabulary can say.
        int refused = FirstRefused(textTokens, Qwen3TtsPrompt.TextTrailerTokens);
        if (refused < 0 && descriptionTokens != null) refused = FirstRefused(descriptionTokens, Qwen3TtsPrompt.DescriptionTrailerTokens);

        string spelled = refused < 0
            ? null
            : await model.DetokenizeAsync(new[] { refused }, true, cancellationToken).ConfigureAwait(false);

        return Qwen3TtsPrompt.Build(descriptionTokens, textTokens, language, vocabulary, _ => spelled);
    }

    private int FirstRefused(IReadOnlyList<int> tokens, int trailer)
    {
        for (int i = Qwen3TtsPrompt.RoleTokens; i < tokens.Count - trailer; i++)
        {
            if (tokens[i] >= vocabulary.FirstSpecial) return tokens[i];
        }

        return -1;
    }

    /// <summary>The whole generation, inside the model's request gate.</summary>
    private async Task<bool> GenerateAsync(Synthesis synthesis, CancellationToken cancellationToken)
    {
        try
        {
            Stopwatch clock = Stopwatch.StartNew();
            await model.RunRowsAsync(handles => PrefillOnWorker(handles, synthesis, cancellationToken), cancellationToken)
                .ConfigureAwait(false);
            synthesis.PromptDuration = clock.Elapsed;

            clock.Restart();
            while (await model.RunRowsAsync(handles => FrameOnWorker(handles, synthesis, cancellationToken), cancellationToken)
                       .ConfigureAwait(false))
            {
            }

            await model.RunRowsAsync(_ => FlushOnWorker(synthesis), cancellationToken).ConfigureAwait(false);
            synthesis.GenerationDuration = clock.Elapsed - synthesis.DecodeDuration;
            return true;
        }
        finally
        {
            try
            {
                // Not with the request's token: a cancelled synthesis still has to give its state back.
                await model.RunRowsAsync(_ => EndOnWorker(), CancellationToken.None).ConfigureAwait(false);
            }
            catch (Exception)
            {
                // Best effort, and never in place of the exception that ended the synthesis: a model that went
                // first (ObjectDisposedException) has released the state with the rest of the projector, and the
                // next synthesis releases any state left behind before it makes its own.
            }
        }
    }

    private bool EndOnWorker()
    {
        native.EndSynthesis();
        return true;
    }

    /// <summary>On the worker: a clean memory, a fresh generation state, and the prompt decoded.</summary>
    private unsafe bool PrefillOnWorker(EngineHandles handles, Synthesis synthesis, CancellationToken cancellationToken)
    {
        model.ClearRowsMemoryOnWorker();
        native.BeginSynthesis(synthesis.Seed);

        Qwen3TtsRow[] rows = synthesis.Rows;
        int[] text = new int[rows.Length];
        List<int> codecs = new List<int>(rows.Length);
        for (int i = 0; i < rows.Length; i++)
        {
            text[i] = rows[i].Text;
            if (rows[i].HasCodec) codecs.Add(rows[i].Codec);
        }

        // P(t) + C(c): both are rows of the same table.
        float[] embeddings = ReadRows(handles.Model, text, width);
        float[] codecRows = codecs.Count == 0 ? Array.Empty<float>() : ReadRows(handles.Model, codecs.ToArray(), width);

        for (int i = 0, c = 0; i < rows.Length; i++)
        {
            if (!rows[i].HasCodec) continue;

            int target = i * width;
            int source = c++ * width;
            for (int j = 0; j < width; j++) embeddings[target + j] += codecRows[source + j];
        }

        IntPtr batch = native.Batch.DangerousGetHandle();
        fixed (float* data = embeddings)
        {
            for (int start = 0; start < rows.Length; start += handles.BatchLength)
            {
                int count = Math.Min(handles.BatchLength, rows.Length - start);
                NativeMethods.llama_batch_ext_clear(batch);

                for (int i = start; i < start + count; i++)
                {
                    AddRow(batch, data + (long)i * width, i, i == rows.Length - 1);
                }

                model.ProcessRowsOnWorker(batch, cancellationToken);
            }
        }

        // An accelerator may still be computing the last batch; waiting here puts that time in the prompt's
        // statistics rather than the first frame's.
        NativeMethods.llama_synchronize(handles.Context);

        synthesis.Position = rows.Length;
        return true;
    }

    /// <summary>
    /// On the worker: one frame - sample the talker's code, run the code predictor, decode a window of frames
    /// when one is full, and feed the frame back. False when the synthesis has ended.
    /// </summary>
    private unsafe bool FrameOnWorker(EngineHandles handles, Synthesis synthesis, CancellationToken cancellationToken)
    {
        float* logits = NativeMethods.llama_get_logits_ith(handles.Context, -1);
        float* hidden = NativeMethods.llama_get_embeddings_ith(handles.Context, -1);
        if (logits == null || hidden == null)
        {
            throw new InferenceException(EngineLog.Describe("The talker produced no logits or no hidden state for its last row."));
        }

        int code = synthesis.Sampler.Next(new ReadOnlySpan<float>(logits + vocabulary.CodecBase, Qwen3TtsVocabulary.CodecVocabularySize));
        if (code == Qwen3TtsVocabulary.CodecEosCode)
        {
            synthesis.Reason = FinishReason.Stop;
            return false;
        }

        IntPtr context = native.Context.DangerousGetHandle();
        MtmdGenInp input = NativeMethods.mtmd_gen_inp_default(context);
        input.Type = MtmdGenProcessType.GenCode;
        input.Code0 = code;
        input.Embd = hidden;
        input.TopK = options.SubtalkerTopK;
        input.TopP = options.SubtalkerTopP;
        input.Temp = options.SubtalkerTemperature;

        MtmdGenOut output = default;
        if (NativeMethods.mtmd_gen_audio_process(context, native.State, &input, &output) != 0
            || output.NCodes != (nuint)Qwen3TtsVocabulary.CodesPerFrame || output.Codes == null || output.Embd == null)
        {
            throw new InferenceException(EngineLog.Describe(
                $"The code predictor failed on frame {synthesis.Frames} (it returned {output.NCodes} codes)."));
        }

        // Both are the state's until the next step, and the decoder below is a step: copy them out first.
        synthesis.AddCodes(new ReadOnlySpan<int>(output.Codes, Qwen3TtsVocabulary.CodesPerFrame));
        float[] next = new float[width];
        for (int j = 0; j < width; j++) next[j] = output.Embd[j] + padRow[j];

        if (synthesis.PendingFrames == WindowFrames) DecodeWindowOnWorker(synthesis);

        if (synthesis.Frames >= synthesis.Settings.MaxNewTokens)
        {
            synthesis.Reason = FinishReason.Length;
            return false;
        }

        if (synthesis.Position >= handles.ContextLength)
        {
            synthesis.Reason = FinishReason.ContextFull;
            return false;
        }

        IntPtr batch = native.Batch.DangerousGetHandle();
        NativeMethods.llama_batch_ext_clear(batch);
        fixed (float* row = next)
        {
            AddRow(batch, row, synthesis.Position, true);
            model.ProcessRowsOnWorker(batch, cancellationToken);
        }

        synthesis.Position++;
        return true;
    }

    /// <summary>On the worker: decodes the frames still pending - the only window allowed to be short.</summary>
    private bool FlushOnWorker(Synthesis synthesis)
    {
        if (synthesis.PendingFrames > 0) DecodeWindowOnWorker(synthesis);
        return true;
    }

    /// <summary>On the worker: code2wav over the pending frames, its decoder state carried over in the generation state.</summary>
    private unsafe void DecodeWindowOnWorker(Synthesis synthesis)
    {
        Stopwatch clock = Stopwatch.StartNew();
        IntPtr context = native.Context.DangerousGetHandle();

        int[] codes = synthesis.TakePendingCodes();
        MtmdGenInp input = NativeMethods.mtmd_gen_inp_default(context);
        input.Type = MtmdGenProcessType.GenWav;
        input.NCodes = (nuint)codes.Length;

        MtmdGenOut output = default;
        int result;
        fixed (int* data = codes)
        {
            input.Codes = data;
            result = NativeMethods.mtmd_gen_audio_process(context, native.State, &input, &output);
        }

        int frames = codes.Length / Qwen3TtsVocabulary.CodesPerFrame;
        if (result != 0 || output.Audio == null || output.NSamples != (nuint)(frames * Qwen3TtsSpeechModel.SamplesPerFrame))
        {
            throw new InferenceException(EngineLog.Describe(
                $"The decoder failed on {frames} frames (it returned {output.NSamples} samples, not "
                + $"{frames * Qwen3TtsSpeechModel.SamplesPerFrame})."));
        }

        float[] audio = new float[(int)output.NSamples];
        new ReadOnlySpan<float>(output.Audio, audio.Length).CopyTo(audio);
        synthesis.AddAudio(audio);
        synthesis.DecodeDuration += clock.Elapsed;
    }

    /// <summary>
    /// Adds one embedding row to the batch at a position - the same position in every rotary section, which is
    /// what a text-and-codec stream is to the talker's interleaved M-RoPE (and what a model with one section
    /// reads the first of).
    /// </summary>
    private unsafe void AddRow(IntPtr batch, float* row, int position, bool output)
    {
        LlamaEmbd embd = new LlamaEmbd { Data = row, NRows = 1, NEmbd = (nuint)width };
        int index = NativeMethods.llama_batch_ext_add_embd(batch, 0, embd);
        if (index < 0)
        {
            throw new InferenceException(EngineLog.Describe($"The engine would not add a row to the batch (error {index})."));
        }

        int* positions = stackalloc int[4] { position, position, position, position };
        if (!NativeMethods.llama_batch_ext_set_pos(batch, index, positions)
            || (output && !NativeMethods.llama_batch_ext_set_output_logits(batch, index, true)))
        {
            throw new InferenceException(EngineLog.Describe("The engine would not set a row's position or output."));
        }
    }

    private void ThrowIfDisposed()
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref disposed) != 0, this);
    }

    /// <summary>What <see cref="SetUpOnWorker"/> found and made.</summary>
    private sealed record SetUp(Qwen3TtsNative Native, Qwen3TtsVocabulary Vocabulary, bool HasSpeakerEncoder, float[] PadRow);

    /// <summary>One synthesis's state, touched by one worker step at a time.</summary>
    private sealed class Synthesis
    {
        private readonly List<int> pending = new List<int>(WindowFrames * Qwen3TtsVocabulary.CodesPerFrame);
        private readonly List<float[]> audio = new List<float[]>();

        internal Synthesis(Qwen3TtsRow[] rows, Qwen3TtsSettings settings, uint seed)
        {
            Rows = rows;
            Settings = settings;
            Seed = seed;
            Sampler = new Qwen3TtsSampler(settings, seed);
            Reason = FinishReason.None;
        }

        internal Qwen3TtsRow[] Rows { get; }

        internal Qwen3TtsSettings Settings { get; }

        internal uint Seed { get; }

        internal Qwen3TtsSampler Sampler { get; }

        /// <summary>The next position of the talker's sequence.</summary>
        internal int Position { get; set; }

        /// <summary>The frames generated, each one decoded or pending.</summary>
        internal int Frames { get; private set; }

        internal int PendingFrames => pending.Count / Qwen3TtsVocabulary.CodesPerFrame;

        internal FinishReason Reason { get; set; }

        internal TimeSpan PromptDuration { get; set; }

        internal TimeSpan GenerationDuration { get; set; }

        internal TimeSpan DecodeDuration { get; set; }

        internal void AddCodes(ReadOnlySpan<int> codes)
        {
            foreach (int code in codes) pending.Add(code);
            Frames++;
        }

        internal int[] TakePendingCodes()
        {
            int[] codes = pending.ToArray();
            pending.Clear();
            return codes;
        }

        internal void AddAudio(float[] samples) => audio.Add(samples);

        internal float[] Samples()
        {
            int length = 0;
            foreach (float[] chunk in audio) length += chunk.Length;

            float[] samples = new float[length];
            int at = 0;
            foreach (float[] chunk in audio)
            {
                Array.Copy(chunk, 0, samples, at, chunk.Length);
                at += chunk.Length;
            }

            return samples;
        }
    }
}
