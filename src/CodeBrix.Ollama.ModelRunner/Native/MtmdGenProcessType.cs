namespace CodeBrix.Ollama.ModelRunner; //was previously: ggml-org/llama.cpp tools/mtmd/mtmd.h;


/// <summary>
/// Which step <c>mtmd_gen_audio_process</c> runs. Mirrors <c>enum mtmd_gen_process_type</c>.
/// </summary>
internal enum MtmdGenProcessType : int
{
    /// <summary>
    /// A backbone hidden state and its sampled first code to the rest of the frame's codes, and the row fed
    /// back to the backbone (<c>MTMD_GEN_PROCESS_TYPE_GEN_CODE</c>). For Qwen3-TTS: the code predictor.
    /// </summary>
    GenCode = 0,

    /// <summary>Codes to PCM samples (<c>MTMD_GEN_PROCESS_TYPE_GEN_WAV</c>). For Qwen3-TTS: code2wav.</summary>
    GenWav = 1,
}
