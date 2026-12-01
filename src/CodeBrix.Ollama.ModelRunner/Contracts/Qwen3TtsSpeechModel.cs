using System;
using System.Threading;
using System.Threading.Tasks;
using CodeBrix.Ollama.Core;

namespace CodeBrix.Ollama.ModelRunner;

/// <summary>
/// The entry point for Qwen3-TTS (<c>Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign</c>, and its <c>-Base</c> sibling):
/// loads the talker GGUF and its projector into an <see cref="ISpeechModel"/> that speaks in a voice described
/// in plain words, at 24 kHz.
/// </summary>
/// <remarks>
/// <para>
/// TWO FILES, BOTH LOCAL, BOTH ON THE NATIVE ENGINE. The talker is a 28-layer Qwen3 language model that reads
/// rows of embeddings and writes the first of sixteen audio codes for every 80 ms frame; the projector
/// (<c>mmproj</c>, run by the libmtmd compiled into this package's native library) holds the five-layer code
/// predictor that writes the other fifteen and the code2wav decoder that turns frames into samples. The pair
/// comes from CodeBrix.Ollama.ModelManager's checkpoint conversion, or from upstream llama.cpp's converter
/// (Base only - upstream cannot convert VoiceDesign's projector), resolved by name with the backbone as
/// <c>ModelPath</c> and the projector as <c>ProjectorPaths[0]</c>.
/// </para>
/// <para>
/// WHAT IT DOES IS THE REFERENCE INFERENCE (QwenLM/Qwen3-TTS, <c>generate_voice_design</c>, non-streaming, the
/// VoiceDesign default). The prompt is laid out exactly as the reference lays it out: the voice description as
/// <c>&lt;|im_start|&gt;user\n{description}&lt;|im_end|&gt;\n</c>, the assistant role, the codec preamble
/// (<c>think, think_bos, language, think_eos</c>, or <c>nothink, think_bos, think_eos</c> when the language is
/// left to the model), then the whole text, each row the sum of a text row and a codec row. The talker samples
/// its code over the 2048 audio codes and end-of-speech only, with the checkpoint's own settings in
/// transformers' order - a repetition penalty of 1.05 over every code generated so far, end-of-speech held back
/// for the first two frames, temperature 0.9, top-k 50, top-p 1.0 - and stops on end-of-speech. Every frame,
/// the code predictor samples the rest at its own temperature 0.9 and top-k 50, and the talker is fed the sum
/// of the frame's sixteen code embeddings and the text pad row. code2wav decodes the frames in windows of 72.
/// </para>
/// <para>
/// LOADING CHECKS THE PAIR. A backbone that is not <c>qwen3tts</c>, whose vocabulary lacks the codec and text
/// control tokens where the checkpoint puts them, or a projector that does not run libmtmd's Qwen3-TTS pipeline
/// at 24 kHz mono, is refused with <see cref="ModelLoadException"/>. The variant is told from the projector: a
/// Base checkpoint's carries a speaker encoder and VoiceDesign's does not. A VoiceDesign model reports
/// <see cref="SpeechModelMetadata.AcceptsVoiceDescription"/>; a Base model does not, and speaks the text with
/// no description and no reference voice - a voice of its own choosing, which is what its shared path gives
/// without the voice-cloning input this package does not offer. A CustomVoice checkpoint is refused.
/// </para>
/// <para>
/// LANGUAGES are read from the model's vocabulary (ten for the 1.7B checkpoints: en, de, es, zh, ja, fr, ko,
/// ru, it, pt). A request's language selects that language's codec row; <see langword="null"/> or the string
/// <c>auto</c> leaves it to the model, which is the reference's default.
/// </para>
/// <para>
/// LONG TEXT. One call writes at most <see cref="DefaultMaxNewTokens"/> frames (163.8 seconds) by default -
/// the reference allows 8192, which needs a <see cref="Qwen3TtsOptions.ContextSize"/> above 8192 - and the
/// prompt and the frames must fit in the context together. The model was trained on utterances, not chapters:
/// split long text at sentence boundaries, synthesize each piece with the same description and seed, and join
/// the samples. A piece that reached the limit comes back with <see cref="SpeechResult.IsTruncated"/> set.
/// </para>
/// <para>
/// THE SEED decides both random streams - the talker's draws, made here, and the code predictor's, made on the
/// projector's graph - so a seed reproduces the samples on the same files, settings, build and hardware.
/// </para>
/// </remarks>
public static class Qwen3TtsSpeechModel
{
    /// <summary>The model's kind, as <see cref="SpeechModelMetadata.Kind"/> reports it, for VoiceDesign and Base alike.</summary>
    public const string Kind = "qwen3-tts";

    /// <summary>The sample frames per second of everything it writes: code2wav's 24 kHz.</summary>
    public const int SampleRate = 24000;

    /// <summary>The samples one frame decodes to: 80 ms at 24 kHz.</summary>
    public const int SamplesPerFrame = 1920;

    /// <summary>The talker's sampling temperature (<c>generation_config.json</c> <c>temperature</c>).</summary>
    public const float DefaultTemperature = 0.9f;

    /// <summary>The talker's top-p (<c>top_p</c>), which keeps every code.</summary>
    public const float DefaultTopP = 1.0f;

    /// <summary>The talker's top-k (<c>top_k</c>).</summary>
    public const int DefaultTopK = 50;

    /// <summary>The talker's repetition penalty (<c>repetition_penalty</c>), applied once to every distinct code generated so far.</summary>
    public const float DefaultRepetitionPenalty = 1.05f;

    /// <summary>
    /// The frame limit of one call: 2048 frames, 163.84 seconds. The reference's is 8192
    /// (<c>max_new_tokens</c>); this one fits the default <see cref="Qwen3TtsOptions.ContextSize"/>.
    /// </summary>
    public const int DefaultMaxNewTokens = 2048;

    /// <summary>The frames before which end-of-speech cannot be written: the reference's <c>min_new_tokens=2</c>.</summary>
    public const int DefaultMinNewTokens = 2;

    /// <summary>The code predictor's temperature (<c>subtalker_temperature</c>).</summary>
    public const float DefaultSubtalkerTemperature = 0.9f;

    /// <summary>The code predictor's top-k (<c>subtalker_top_k</c>).</summary>
    public const int DefaultSubtalkerTopK = 50;

    /// <summary>The code predictor's top-p (<c>subtalker_top_p</c>), which keeps every code.</summary>
    public const float DefaultSubtalkerTopP = 1.0f;

    /// <summary>The value of <see cref="SpeechRequest.Language"/> that leaves the language to the model, as <see langword="null"/> does.</summary>
    public const string AutoLanguage = "auto";

    /// <summary>
    /// Loads Qwen3-TTS out of its two GGUF files: the talker (backbone) and the projector.
    /// </summary>
    /// <param name="modelPath">The talker GGUF - a model store's <c>ModelPath</c>.</param>
    /// <param name="projectorPath">The projector GGUF - a model store's <c>ProjectorPaths[0]</c>.</param>
    /// <param name="options">How to load the two, or <see langword="null"/> for the defaults.</param>
    /// <param name="cancellationToken">A token to cancel the load.</param>
    /// <returns>The model. Dispose it to release both files' weights.</returns>
    /// <exception cref="ArgumentException">A path is not set, or an option is out of range.</exception>
    /// <exception cref="ModelLoadException">
    /// Either file is missing or unreadable, the talker is not Qwen3-TTS's, the projector is not its pipeline, or
    /// the checkpoint is a variant this driver does not run.
    /// </exception>
    /// <exception cref="NativeLibraryException">The native engine could not be loaded.</exception>
    public static Task<ISpeechModel> LoadFromFilesAsync(
        string modelPath,
        string projectorPath,
        Qwen3TtsOptions options = null,
        CancellationToken cancellationToken = default)
    {
        RequireCoreContract();
        if (string.IsNullOrWhiteSpace(modelPath)) throw new ArgumentException("The Qwen3-TTS talker GGUF file's path is required.", nameof(modelPath));
        if (string.IsNullOrWhiteSpace(projectorPath)) throw new ArgumentException("The Qwen3-TTS projector GGUF file's path is required.", nameof(projectorPath));

        return Qwen3TtsSpeechDriver.LoadAsync(modelPath, projectorPath, Copy(options), cancellationToken);
    }

    /// <summary>A copy of the caller's options, checked, so that changing them later changes nothing here.</summary>
    /// <param name="options">The caller's options, or <see langword="null"/>.</param>
    /// <returns>The copy.</returns>
    internal static Qwen3TtsOptions Copy(Qwen3TtsOptions options)
    {
        Qwen3TtsOptions source = options ?? new Qwen3TtsOptions();
        if (source.ContextSize == 0)
        {
            throw new ArgumentException($"{nameof(Qwen3TtsOptions)}.{nameof(Qwen3TtsOptions.ContextSize)} must be at least 1.", nameof(options));
        }

        if (!float.IsFinite(source.SubtalkerTemperature) || source.SubtalkerTemperature <= 0f)
        {
            throw new ArgumentException(
                $"{nameof(Qwen3TtsOptions)}.{nameof(Qwen3TtsOptions.SubtalkerTemperature)} must be finite and above 0 "
                + "(the code predictor always samples, as the reference's does).", nameof(options));
        }

        if (source.SubtalkerTopK < 0)
        {
            throw new ArgumentException(
                $"{nameof(Qwen3TtsOptions)}.{nameof(Qwen3TtsOptions.SubtalkerTopK)} must be at least 0; 0 keeps every code.",
                nameof(options));
        }

        if (!float.IsFinite(source.SubtalkerTopP) || source.SubtalkerTopP <= 0f || source.SubtalkerTopP > 1f)
        {
            throw new ArgumentException(
                $"{nameof(Qwen3TtsOptions)}.{nameof(Qwen3TtsOptions.SubtalkerTopP)} must be above 0 and at most 1.",
                nameof(options));
        }

        return new Qwen3TtsOptions
        {
            ContextSize = source.ContextSize,
            GpuLayers = source.GpuLayers,
            Threads = source.Threads,
            BatchThreads = source.BatchThreads,
            MaxThreads = source.MaxThreads,
            LoadMode = source.LoadMode,
            DefaultVoiceDescription = source.DefaultVoiceDescription,
            SubtalkerTemperature = source.SubtalkerTemperature,
            SubtalkerTopK = source.SubtalkerTopK,
            SubtalkerTopP = source.SubtalkerTopP,
        };
    }

    //Every public door of this package checks the CodeBrix.Ollama.Core it was built against, so a mismatched
    //install is told so here, in a sentence of its own, rather than deep inside an unrelated call.
    private static void RequireCoreContract() =>
        CoreContract.Require(CoreContract.Revision, "CodeBrix.Ollama.ModelRunner");
}
