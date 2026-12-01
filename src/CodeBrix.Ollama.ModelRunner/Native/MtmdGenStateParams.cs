using System.Runtime.InteropServices;

namespace CodeBrix.Ollama.ModelRunner; //was previously: ggml-org/llama.cpp tools/mtmd/mtmd.h;

/// <summary>
/// How a generation state is created: <c>struct mtmd_gen_state_params</c>. 4 bytes.
/// </summary>
/// <remarks>
/// The seed starts the state's random stream - for Qwen3-TTS, the uniform draws the code predictor samples
/// its fifteen acoustic codes with - and is fixed for the state's life: <c>mtmd_gen_state_reset</c> clears
/// the decoder but keeps the stream, so a new seed needs a new state.
/// </remarks>
[StructLayout(LayoutKind.Sequential)]
internal struct MtmdGenStateParams
{
    /// <summary>The seed; <see cref="uint.MaxValue"/> (the default) asks for a random one.</summary>
    public uint Seed;
}
