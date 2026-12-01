using System.Runtime.InteropServices;

namespace CodeBrix.Ollama.ModelRunner; //was previously: ggml-org/llama.cpp tools/mtmd/mtmd.h;

/// <summary>
/// One step of an audio-generation pipeline: <c>struct mtmd_gen_inp</c>, field for field and in header order.
/// 112 bytes on a 64-bit platform.
/// </summary>
/// <remarks>
/// <para>
/// Start from <c>mtmd_gen_inp_default(ctx)</c>, which fills in the pipeline's own sampling defaults, and set
/// only what the step needs. For Qwen3-TTS: a <see cref="MtmdGenProcessType.GenCode"/> step takes
/// <see cref="Code0"/> (the talker's code, 0 to 3071), <see cref="Embd"/> (the talker's final-norm hidden
/// state, n_embd floats) and the code predictor's <see cref="TopK"/>, <see cref="TopP"/> and
/// <see cref="Temp"/> (applied only with llama-native-tools patch 002); a
/// <see cref="MtmdGenProcessType.GenWav"/> step takes <see cref="Codes"/> and <see cref="NCodes"/>.
/// </para>
/// <para>
/// The pointers are read during the call and not kept, so pinned managed memory is enough.
/// </para>
/// </remarks>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct MtmdGenInp
{
    /// <summary>Which step to run.</summary>
    public MtmdGenProcessType Type;

    /// <summary>GEN_CODE: the first code the backbone sampled.</summary>
    public int Code0;

    /// <summary>GEN_CODE: the backbone's hidden state, n_embd floats.</summary>
    public float* Embd;

    /// <summary>GEN_CODE: top-k of the pipeline's own sampler; 0 or at least the vocabulary keeps every code.</summary>
    public int TopK;

    /// <summary>GEN_CODE: top-p of the pipeline's own sampler; 1 keeps every code.</summary>
    public float TopP;

    /// <summary>The sampling temperature, or the noise scale of a flow-matching decoder.</summary>
    public float Temp;

    /// <summary>A repetition penalty on sampled codes, for the pipelines that take one; at most 1 is off.</summary>
    public float PenaltyRepeat;

    /// <summary>The frames that penalty looks back on.</summary>
    public int PenaltyLastN;

    /// <summary>GEN_WAV: the codes, frame-major (for Qwen3-TTS sixteen per frame, the talker's first).</summary>
    public int* Codes;

    /// <summary>GEN_WAV: how many ints <see cref="Codes"/> holds.</summary>
    public nuint NCodes;

    /// <summary>Continuous features, for the pipelines that take them instead of codes; null otherwise.</summary>
    public float* Feats;

    /// <summary>How many floats <see cref="Feats"/> holds.</summary>
    public nuint NFeats;

    /// <summary>Kokoro's speaking speed; 1.0 by default.</summary>
    public float Speed;

    /// <summary>A backbone state, for the pipelines that read one; null otherwise.</summary>
    public byte* BackboneState;

    /// <summary>How many bytes <see cref="BackboneState"/> holds.</summary>
    public nuint BackboneStateSize;

    /// <summary>The positions <see cref="BackboneState"/> covers.</summary>
    public int BackboneNPast;

    /// <summary>Flow-matching solver steps; at most 0 is the model's default.</summary>
    public int NSteps;

    /// <summary>A classifier-free guidance scale; at most 0 is the model's default.</summary>
    public float CfgScale;
}
