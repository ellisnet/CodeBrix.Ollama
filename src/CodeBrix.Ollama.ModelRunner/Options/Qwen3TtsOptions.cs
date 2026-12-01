namespace CodeBrix.Ollama.ModelRunner;

/// <summary>
/// How a Qwen3-TTS speech model is loaded: the talker's context and threads, where the projector runs, the
/// code predictor's sampling, and the voice used when a request describes none. Every property has a default
/// that loads the model as its reference inference runs it.
/// </summary>
/// <remarks>
/// <para>
/// The TALKER's generation settings - temperature, top-p, top-k, the repetition penalty and the frame limits -
/// are not here: they are per request, in <see cref="SpeechRequest.Options"/>, and their defaults are the
/// checkpoint's <c>generation_config.json</c> (see <see cref="Qwen3TtsSpeechModel"/>).
/// </para>
/// <para>
/// The CODE PREDICTOR (the reference's "subtalker") samples the fifteen acoustic codes of every frame on the
/// projector's own graph. Its settings are here, fixed for the model's life, because they are a property of
/// how the model is run rather than of one piece of text; their defaults are the same file's
/// <c>subtalker_temperature</c> 0.9, <c>subtalker_top_k</c> 50 and <c>subtalker_top_p</c> 1.0. It applies no
/// repetition penalty, as the reference applies none (its configuration's <c>repetition_penalty</c> is 1.0).
/// </para>
/// </remarks>
public sealed class Qwen3TtsOptions
{
    /// <summary>
    /// The talker's context, in positions: the prompt (the voice description, the text and ten rows of framing)
    /// plus every frame it may generate. Default 4096, which holds the default
    /// <see cref="Qwen3TtsSpeechModel.DefaultMaxNewTokens"/> of 2048 frames after a prompt of up to 2048 rows.
    /// The key/value cache is proportional to it - 114,688 bytes per position at the default F16 cache type, so
    /// 470 MB at the default - and leaving it to the model's trained context (32,768) would cost 3.8 GB.
    /// </summary>
    public uint ContextSize { get; set; } = 4096;

    /// <summary>
    /// How many of the talker's layers to put on an accelerator. <see langword="null"/> (the default) lets the
    /// engine decide; 0 keeps everything on the CPU, and then the projector's code predictor and decoder run on
    /// the CPU as well. See <see cref="ModelRunnerOptions.GpuLayers"/>.
    /// </summary>
    public int? GpuLayers { get; set; }

    /// <summary>
    /// Threads for generating frames, used by the talker and by the projector; <see langword="null"/> for the
    /// engine's default. See <see cref="ModelRunnerOptions.Threads"/>.
    /// </summary>
    public int? Threads { get; set; }

    /// <summary>Threads for evaluating the prompt; <see langword="null"/> follows <see cref="Threads"/>. See <see cref="ModelRunnerOptions.BatchThreads"/>.</summary>
    public int? BatchThreads { get; set; }

    /// <summary>A ceiling on the thread count the engine picks by itself. See <see cref="ModelRunnerOptions.MaxThreads"/>.</summary>
    public int? MaxThreads { get; set; }

    /// <summary>How the talker's weights are read. <see cref="ModelLoadMode.MemoryMap"/> by default.</summary>
    public ModelLoadMode LoadMode { get; set; } = ModelLoadMode.MemoryMap;

    /// <summary>
    /// The voice description used when a request gives no <see cref="SpeechRequest.VoiceDescription"/>.
    /// <see langword="null"/> (the default) is the reference's own behaviour for a missing description: no
    /// description block at all, and the model chooses a voice by itself - a different one for every seed.
    /// Ignored by a Base checkpoint, which takes no description.
    /// </summary>
    public string DefaultVoiceDescription { get; set; }

    /// <summary>
    /// The code predictor's sampling temperature. Default
    /// <see cref="Qwen3TtsSpeechModel.DefaultSubtalkerTemperature"/> (0.9). Finite and above 0.
    /// </summary>
    public float SubtalkerTemperature { get; set; } = Qwen3TtsSpeechModel.DefaultSubtalkerTemperature;

    /// <summary>
    /// The code predictor's top-k. Default <see cref="Qwen3TtsSpeechModel.DefaultSubtalkerTopK"/> (50). At least
    /// 0; 0 keeps every code.
    /// </summary>
    public int SubtalkerTopK { get; set; } = Qwen3TtsSpeechModel.DefaultSubtalkerTopK;

    /// <summary>
    /// The code predictor's top-p. Default <see cref="Qwen3TtsSpeechModel.DefaultSubtalkerTopP"/> (1.0, which
    /// keeps every code). Above 0 and at most 1.
    /// </summary>
    public float SubtalkerTopP { get; set; } = Qwen3TtsSpeechModel.DefaultSubtalkerTopP;
}
