using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Threading;
using System.Threading.Tasks;

namespace CodeBrix.Ollama.ModelRunner; //was previously: OpenBMB/VoxCPM src/voxcpm/core.py@300e426 (VoxCPM._generate, voice design);

/// <summary>
/// VoxCPM2 behind <see cref="ISpeechModel"/>: the bundle's seven graphs, its tokenizer, and the voice-design loop
/// over them.
/// </summary>
/// <remarks>
/// <para>
/// ONE SYNTHESIS, IN ORDER. The request is checked and its settings resolved (<see cref="VoxCpm2Settings"/>); the
/// text is built with its description (<see cref="VoxCpm2Prompt"/>) and tokenized
/// (<see cref="VoxCpm2TextTokenizer"/>); the limits for that length are worked out; the generation loop
/// (<see cref="VoxCpm2Generator"/>) writes the patches, retrying a run-away attempt; the audio VAE decodes them
/// (<see cref="VoxCpm2AudioDecoder"/>).
/// </para>
/// <para>
/// ONE AT A TIME, refused rather than queued, and checked before anything is done, so a refused call leaves the
/// one in progress untouched. The graphs stay loaded between calls and are released with the model.
/// </para>
/// </remarks>
internal sealed class VoxCpm2SpeechDriver : ISpeechModel
{
    private readonly VoxCpm2Bundle bundle;
    private readonly VoxCpm2Graphs graphs;
    private readonly VoxCpm2TextTokenizer tokenizer;
    private readonly VoxCpm2Generator generator;
    private int busy;
    private int disposed;

    private VoxCpm2SpeechDriver(
        VoxCpm2Bundle bundle, VoxCpm2Graphs graphs, VoxCpm2TextTokenizer tokenizer, IVoxCpm2Network network, VoxCpm2Options options)
    {
        this.bundle = bundle;
        this.graphs = graphs;
        this.tokenizer = tokenizer;

        VoxCpm2FlowSampler sampler = new VoxCpm2FlowSampler(
            options.InferenceTimesteps,
            options.CfgValue,
            bundle.SwayCoefficient,
            bundle.UseCfgZeroStar,
            bundle.CfgZeroStarEpsilon,
            bundle.ZeroInitFraction);
        generator = new VoxCpm2Generator(
            network, sampler, (float)bundle.Temperature, options.RetryBadCase, options.MaxAttempts);

        Metadata = new SpeechModelMetadata(
            VoxCpm2SpeechModel.Kind,
            bundle.SampleRate,
            1,
            true,
            VoxCpm2SpeechModel.Languages,
            Array.Empty<string>());
    }

    /// <inheritdoc />
    public SpeechModelMetadata Metadata { get; }

    /// <summary>
    /// Reads the bundle's metadata and tokenizer, checks them, and loads the seven graphs, largest first.
    /// </summary>
    /// <param name="files">The bundle's files.</param>
    /// <param name="options">The options, already copied and checked.</param>
    /// <param name="cancellationToken">A token to cancel the load.</param>
    /// <returns>The model.</returns>
    /// <exception cref="ModelLoadException">A file is missing, or the bundle is not one this library reads.</exception>
    internal static async Task<ISpeechModel> LoadAsync(
        IReadOnlyDictionary<string, string> files, VoxCpm2Options options, CancellationToken cancellationToken)
    {
        string metadataPath = RequireFile(files, VoxCpm2Bundle.MetadataFileName);
        if (!File.Exists(metadataPath))
        {
            throw new ModelLoadException($"There is no VoxCPM2 bundle metadata file at '{metadataPath}'.");
        }

        string json = await File.ReadAllTextAsync(metadataPath, cancellationToken).ConfigureAwait(false);
        VoxCpm2Bundle bundle = VoxCpm2Bundle.Parse(json, metadataPath);

        foreach (string name in bundle.GraphFileNames()) RequireFile(files, name);

        // The tokenizer first: it is quick to refuse, and a wrong bundle is better found before gigabytes of
        // weights have been read.
        VoxCpm2TextTokenizer tokenizer = await VoxCpm2TextTokenizer.LoadAsync(
            RequireFile(files, VoxCpm2Bundle.TokenizerFileName),
            RequireFile(files, VoxCpm2Bundle.TokenizerConfigFileName),
            bundle.AppendTokenIds,
            cancellationToken).ConfigureAwait(false);
        RequireTokenizer(tokenizer, bundle);

        VoxCpm2Graphs graphs = await VoxCpm2Graphs.LoadAsync(bundle, files, options.RunnerOptions, cancellationToken)
            .ConfigureAwait(false);
        return new VoxCpm2SpeechDriver(bundle, graphs, tokenizer, new VoxCpm2GraphNetwork(bundle, graphs), options);
    }

    /// <summary>A model over networks the caller supplies, for tests of everything around the graphs.</summary>
    /// <param name="bundle">The bundle's metadata.</param>
    /// <param name="graphs">The graphs, whose audio decoder is used; the driver owns and disposes them.</param>
    /// <param name="tokenizer">The tokenizer.</param>
    /// <param name="network">The networks the loop runs on.</param>
    /// <param name="options">The options, already copied and checked.</param>
    /// <returns>The model.</returns>
    internal static VoxCpm2SpeechDriver Create(
        VoxCpm2Bundle bundle, VoxCpm2Graphs graphs, VoxCpm2TextTokenizer tokenizer, IVoxCpm2Network network, VoxCpm2Options options)
    {
        return new VoxCpm2SpeechDriver(bundle, graphs, tokenizer, network, options);
    }

    /// <summary>The latent frames one decoder run takes; smaller in tests to exercise the chunking.</summary>
    internal int ChunkFrames { get; set; } = VoxCpm2AudioDecoder.DefaultChunkFrames;

    /// <inheritdoc />
    public async Task<SpeechResult> SynthesizeAsync(SpeechRequest request, CancellationToken cancellationToken = default)
    {
        if (request == null) throw new ArgumentNullException(nameof(request));
        ThrowIfDisposed();

        if (string.IsNullOrEmpty(request.Text) || VoxCpm2Prompt.Strip(request.Text).Length == 0)
        {
            throw new ArgumentException("There is no text to speak.", nameof(SpeechRequest.Text));
        }

        SpeechLanguage.Require(request.Language, Metadata);
        VoxCpm2Settings settings = VoxCpm2Settings.Resolve(request.Options, bundle);

        if (Interlocked.CompareExchange(ref busy, 1, 0) != 0)
        {
            throw new InferenceException(
                "This VoxCPM2 model is already synthesizing. A second synthesis is refused rather than queued; await "
                + "the first, or load another instance to synthesize concurrently.");
        }

        try
        {
            Stopwatch total = Stopwatch.StartNew();
            uint seed = SpeechSeed.Resolve(request.Seed);

            string text = VoxCpm2Prompt.Build(request.VoiceDescription, request.Text);
            VoxCpm2TokenizedText prompt = tokenizer.Encode(text);
            VoxCpm2Limits limits = settings.LimitsFor(prompt.TextLength, prompt.Ids.Length, bundle);

            VoxCpm2Generation generation = await generator
                .GenerateAsync(prompt.Ids, limits, seed, cancellationToken)
                .ConfigureAwait(false);
            if (generation.Patches.Count == 0)
            {
                throw new InferenceException($"VoxCPM2 produced no audio. Seed {seed}.");
            }

            Stopwatch decode = Stopwatch.StartNew();
            int frames = generation.Patches.Count * bundle.PatchSize;
            float[] latents = VoxCpm2AudioDecoder.Latents(generation.Patches, bundle.FeatureSize, bundle.PatchSize);
            float[] samples = await VoxCpm2AudioDecoder.DecodeAsync(
                graphs.AudioDecoder,
                latents,
                bundle.FeatureSize,
                frames,
                bundle.SamplesPerLatentFrame,
                bundle.LeftContextFrames,
                ChunkFrames,
                cancellationToken).ConfigureAwait(false);
            decode.Stop();
            total.Stop();

            return new SpeechResult(samples, bundle.SampleRate, 1, seed, generation.FinishReason,
                new SpeechStatistics
                {
                    PromptTokens = prompt.Ids.Length,
                    GeneratedTokens = generation.GeneratedPatches,
                    AudioTokens = generation.Patches.Count,
                    DiscardedTokens = generation.GeneratedPatches - generation.Patches.Count,
                    Retries = generation.Attempts - 1,
                    CodecFrames = frames,
                    PromptDuration = generation.PrefillDuration,
                    GenerationDuration = generation.GenerationDuration,
                    DecodeDuration = decode.Elapsed,
                    TotalDuration = total.Elapsed,
                });
        }
        finally
        {
            Volatile.Write(ref busy, 0);
        }
    }

    /// <summary>Holds the tokenizer to the bundle: the same size as the embedding table, and the audio-start token where it says.</summary>
    /// <param name="tokenizer">The tokenizer.</param>
    /// <param name="bundle">The bundle.</param>
    /// <exception cref="ModelLoadException">They disagree.</exception>
    internal static void RequireTokenizer(VoxCpm2TextTokenizer tokenizer, VoxCpm2Bundle bundle)
    {
        SentencePieceBpeTokenizer inner = tokenizer.Inner;
        if (inner.Size != bundle.VocabularySize)
        {
            throw new ModelLoadException(
                $"The VoxCPM2 tokenizer reaches {inner.Size} token numbers, and the bundle's embedding table has "
                + $"{bundle.VocabularySize} rows: they are not the same model's.");
        }

        if (!inner.TryGetId("<|audio_start|>", out int start) || start != bundle.AudioStartToken)
        {
            throw new ModelLoadException(
                $"The VoxCPM2 tokenizer does not put <|audio_start|> at {bundle.AudioStartToken}, where the bundle appends it.");
        }
    }

    private static string RequireFile(IReadOnlyDictionary<string, string> files, string name)
    {
        if (!files.TryGetValue(name, out string path) || string.IsNullOrWhiteSpace(path))
        {
            throw new ModelLoadException(
                $"The VoxCPM2 bundle's files do not include '{name}'. Export the model with CodeBrix.Ollama.ModelManager's "
                + "VoxCpm2 route and pass every file of the result.");
        }

        return path;
    }

    /// <summary>Releases the graphs.</summary>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref disposed, 1) != 0) return;
        graphs.Dispose();
    }

    /// <summary>Releases the graphs.</summary>
    /// <returns>A task that completes when they are released.</returns>
    public async ValueTask DisposeAsync()
    {
        if (Interlocked.Exchange(ref disposed, 1) != 0) return;
        await graphs.DisposeAsync().ConfigureAwait(false);
    }

    private void ThrowIfDisposed()
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref disposed) != 0, this);
    }
}
