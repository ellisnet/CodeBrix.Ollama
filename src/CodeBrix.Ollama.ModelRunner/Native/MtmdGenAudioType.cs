namespace CodeBrix.Ollama.ModelRunner; //was previously: ggml-org/llama.cpp tools/mtmd/mtmd.h;


/// <summary>
/// Which audio-generation pipeline a libmtmd context's projector runs. Mirrors <c>enum mtmd_gen_audio_type</c>
/// at llama.cpp b12891; only the values this binding acts on are named, and the order is the header's.
/// </summary>
internal enum MtmdGenAudioType : int
{
    /// <summary>The projector generates no audio (<c>MTMD_GEN_AUDIO_TYPE_NONE</c>).</summary>
    None = 0,

    /// <summary>Qwen3-TTS: talker codes, code predictor, code2wav (<c>MTMD_GEN_AUDIO_TYPE_QWEN3TTS</c>).</summary>
    Qwen3Tts = 1,

    /// <summary>Pocket TTS (<c>MTMD_GEN_AUDIO_TYPE_POCKETTTS</c>).</summary>
    PocketTts = 2,

    /// <summary>Soprano (<c>MTMD_GEN_AUDIO_TYPE_SOPRANO</c>).</summary>
    Soprano = 3,

    /// <summary>LFM3-Audio (<c>MTMD_GEN_AUDIO_TYPE_LFM3A</c>).</summary>
    Lfm3a = 4,

    /// <summary>Chatterbox (<c>MTMD_GEN_AUDIO_TYPE_CHATTERBOX</c>).</summary>
    Chatterbox = 5,

    /// <summary>Drama 3 (<c>MTMD_GEN_AUDIO_TYPE_DRAMA3</c>).</summary>
    Drama3 = 6,

    /// <summary>ZONOS3 (<c>MTMD_GEN_AUDIO_TYPE_ZONOS3</c>).</summary>
    Zonos3 = 7,

    /// <summary>YuE2 (<c>MTMD_GEN_AUDIO_TYPE_YUE2</c>).</summary>
    Yue2 = 8,

    /// <summary>MiniMax Music 3 (<c>MTMD_GEN_AUDIO_TYPE_MINIMAX_MUSIC3</c>).</summary>
    MinimaxMusic3 = 9,

    /// <summary>Fish S2 (<c>MTMD_GEN_AUDIO_TYPE_FISH_S2</c>).</summary>
    FishS2 = 10,

    /// <summary>Moshi (<c>MTMD_GEN_AUDIO_TYPE_MOSHI</c>).</summary>
    Moshi = 11,

    /// <summary>Kokoro (<c>MTMD_GEN_AUDIO_TYPE_KOKORO</c>).</summary>
    Kokoro = 12,

    /// <summary>tiny-voca (<c>MTMD_GEN_AUDIO_TYPE_TINY_VOCA</c>).</summary>
    TinyVoca = 13,

    /// <summary>VoxCPM2 (<c>MTMD_GEN_AUDIO_TYPE_VOXCPM2</c>).</summary>
    VoxCpm2 = 14,
}
