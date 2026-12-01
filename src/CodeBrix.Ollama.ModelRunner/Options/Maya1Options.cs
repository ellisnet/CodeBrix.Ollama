namespace CodeBrix.Ollama.ModelRunner;

/// <summary>
/// How a Maya1 speech model is loaded: the language model's context and threads, the codec's runner options,
/// and the two prompt choices the publisher's own history leaves open. Every property has a default that
/// loads the model as its card describes it.
/// </summary>
/// <remarks>
/// The generation settings - temperature, top-p, top-k, the repetition penalty and the token limits - are not
/// here: they are per request, in <see cref="SpeechRequest.Options"/>, and their defaults are the model card's.
/// </remarks>
public sealed class Maya1Options
{
    /// <summary>
    /// The language model's context, in tokens: the prompt plus everything it may generate. Default 4096,
    /// which holds the longest generation the card allows (2048 tokens) after a prompt of up to 2048 tokens.
    /// The key/value cache is proportional to it - about 115 KB per token at the default cache type - and
    /// leaving it to the model's trained context (131,072) would cost about 15 GB.
    /// </summary>
    public uint ContextSize { get; set; } = 4096;

    /// <summary>
    /// How many of the language model's layers to put on an accelerator. <see langword="null"/> (the default)
    /// lets the engine decide; 0 keeps everything on the CPU. See <see cref="ModelRunnerOptions.GpuLayers"/>.
    /// </summary>
    public int? GpuLayers { get; set; }

    /// <summary>Threads for generating tokens; <see langword="null"/> for the engine's default. See <see cref="ModelRunnerOptions.Threads"/>.</summary>
    public int? Threads { get; set; }

    /// <summary>Threads for evaluating the prompt; <see langword="null"/> follows <see cref="Threads"/>. See <see cref="ModelRunnerOptions.BatchThreads"/>.</summary>
    public int? BatchThreads { get; set; }

    /// <summary>A ceiling on the thread count the engine picks by itself. See <see cref="ModelRunnerOptions.MaxThreads"/>.</summary>
    public int? MaxThreads { get; set; }

    /// <summary>How the language model's weights are read. <see cref="ModelLoadMode.MemoryMap"/> by default.</summary>
    public ModelLoadMode LoadMode { get; set; } = ModelLoadMode.MemoryMap;

    /// <summary>
    /// How the SNAC codec's graph is loaded and run on the managed interpreter - its thread count above all -
    /// or <see langword="null"/> (the default) for <see cref="OnnxRunnerOptions"/>' defaults.
    /// </summary>
    public OnnxRunnerOptions SnacOptions { get; set; }

    /// <summary>
    /// The voice used when a request gives no <see cref="SpeechRequest.VoiceDescription"/>. Default
    /// <see cref="Maya1SpeechModel.DefaultVoiceDescription"/>, the model card's own example.
    /// </summary>
    public string DefaultVoiceDescription { get; set; } = Maya1SpeechModel.DefaultVoiceDescription;

    /// <summary>
    /// Whether to put one more <c>&lt;|begin_of_text|&gt;</c> in front of the prompt. False (the default) is
    /// the prompt the current model card builds, <c>[SOH, BOS, ...]</c>. True is <c>[BOS, SOH, BOS, ...]</c>:
    /// what the publisher's code produced from November 2025 to October 2026, before it began tokenizing with
    /// <c>add_special_tokens=False</c>, and what its vLLM server still produces. The weights did not change; it
    /// exists to compare with audio made in that period.
    /// </summary>
    public bool PrependExtraBos { get; set; }
}
