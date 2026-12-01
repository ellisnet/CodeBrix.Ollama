using System.Runtime.InteropServices;

namespace CodeBrix.Ollama.ModelRunner; //was previously: ggml-org/llama.cpp tools/mtmd/mtmd.h;

/// <summary>
/// What a libmtmd context says about the audio it generates: <c>struct mtmd_gen_audio_info</c>, returned by
/// value from <c>mtmd_gen_audio_get_info</c>. 32 bytes on a 64-bit platform.
/// </summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct MtmdGenAudioInfo
{
    /// <summary>The pipeline, or <see cref="MtmdGenAudioType.None"/> when the projector generates no audio.</summary>
    public MtmdGenAudioType Type;

    /// <summary>Samples per second; 24000 for Qwen3-TTS.</summary>
    public int SampleRate;

    /// <summary>Channels, interleaved in the output; 1 for mono.</summary>
    public int NChannels;

    /// <summary>The weight variant's name, owned by the context; may be empty or null.</summary>
    public byte* ModelVariant;

    /// <summary>How many predefined voices the projector carries.</summary>
    public int NVoices;
}
