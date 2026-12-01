using System;
using System.Collections.Generic;

namespace CodeBrix.Ollama.ModelRunner; //was previously: QwenLM/Qwen3-TTS modeling_qwen3_tts.py@022e286 (speaker_encoder only for tts_model_type "base", L1822-1825);

/// <summary>
/// Which Qwen3-TTS checkpoint a loaded pair is, and the rule that tells.
/// </summary>
/// <remarks>
/// <para>
/// THE PROJECTOR DECIDES FIRST. The reference builds a speaker encoder only for <c>tts_model_type == "base"</c>,
/// and a converter writes it into the projector as libmtmd's audio encoder; a projector with one is Base.
/// VoiceDesign's has none (it is "gen-only": the code predictor and code2wav).
/// </para>
/// <para>
/// THE NAME DECIDES THE REST. A Base checkpoint converted without its speaker encoder is told by its GGUF name
/// (<c>general.finetune</c> or <c>general.name</c> containing "Base"); a CustomVoice checkpoint - by the same
/// names, or by the speaker tokens its vocabulary carries - is refused: its prompt takes a speaker id and an
/// optional style instruction, which this driver does not build. Everything else is VoiceDesign.
/// </para>
/// </remarks>
internal enum Qwen3TtsVariant
{
    /// <summary>VoiceDesign: the voice is described in words, with no reference audio.</summary>
    VoiceDesign = 0,

    /// <summary>Base: the voice-cloning checkpoint, run here without a reference - a voice of its own choosing.</summary>
    Base = 1,
}

/// <summary>The rule of <see cref="Qwen3TtsVariant"/>.</summary>
internal static class Qwen3TtsVariants
{
    /// <summary>Tells which checkpoint a loaded pair is.</summary>
    /// <param name="hasSpeakerEncoder">Whether the projector has an audio (speaker) encoder.</param>
    /// <param name="hasSpeakerTokens">Whether the vocabulary names speakers.</param>
    /// <param name="metadata">The talker GGUF's metadata, or <see langword="null"/>.</param>
    /// <param name="path">The talker's file, for the message.</param>
    /// <returns>The variant.</returns>
    /// <exception cref="ModelLoadException">The checkpoint is CustomVoice.</exception>
    internal static Qwen3TtsVariant Detect(
        bool hasSpeakerEncoder, bool hasSpeakerTokens, IReadOnlyDictionary<string, string> metadata, string path)
    {
        string name = Value(metadata, "general.finetune") + " " + Value(metadata, "general.name");

        if (hasSpeakerTokens || name.Contains("CustomVoice", StringComparison.OrdinalIgnoreCase))
        {
            throw new ModelLoadException(
                $"'{path}' is a Qwen3-TTS CustomVoice checkpoint, whose prompt names one of its built-in speakers; "
                + "this driver runs VoiceDesign (a voice described in words) and Base.");
        }

        if (hasSpeakerEncoder) return Qwen3TtsVariant.Base;
        if (name.Contains("Base", StringComparison.OrdinalIgnoreCase)) return Qwen3TtsVariant.Base;
        return Qwen3TtsVariant.VoiceDesign;
    }

    private static string Value(IReadOnlyDictionary<string, string> metadata, string key) =>
        metadata != null && metadata.TryGetValue(key, out string value) && value != null ? value : string.Empty;
}
