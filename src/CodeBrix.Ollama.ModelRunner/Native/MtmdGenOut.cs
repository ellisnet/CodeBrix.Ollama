using System.Runtime.InteropServices;

namespace CodeBrix.Ollama.ModelRunner; //was previously: ggml-org/llama.cpp tools/mtmd/mtmd.h;

/// <summary>
/// What one step of an audio-generation pipeline produced: <c>struct mtmd_gen_out</c>, field for field.
/// 64 bytes on a 64-bit platform.
/// </summary>
/// <remarks>
/// Every pointer is owned by the generation state and stays valid only until the next
/// <c>mtmd_gen_audio_process</c> call with that state, so whatever is wanted is copied out at once.
/// </remarks>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct MtmdGenOut
{
    /// <summary>GEN_CODE: the frame's codes (for Qwen3-TTS sixteen, the first being the one passed in).</summary>
    public int* Codes;

    /// <summary>How many ints <see cref="Codes"/> holds.</summary>
    public nuint NCodes;

    /// <summary>The continuous counterpart of the codes, for the pipelines that have one.</summary>
    public float* Feats;

    /// <summary>How many floats <see cref="Feats"/> holds.</summary>
    public nuint NFeats;

    /// <summary>GEN_CODE: the row to feed back to the backbone, n_embd floats.</summary>
    public float* Embd;

    /// <summary>Set by the pipelines whose end-of-speech head is in the projector; never by Qwen3-TTS.</summary>
    public byte IsEos;

    /// <summary>GEN_WAV: the PCM samples, F32 in [-1, 1], channels interleaved.</summary>
    public float* Audio;

    /// <summary>How many floats <see cref="Audio"/> holds, over all channels.</summary>
    public nuint NSamples;
}
