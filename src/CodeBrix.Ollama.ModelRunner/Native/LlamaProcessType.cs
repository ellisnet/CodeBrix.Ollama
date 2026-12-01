namespace CodeBrix.Ollama.ModelRunner; //was previously: ggml-org/llama.cpp include/llama.h;


/// <summary>
/// What <c>llama_process</c> runs an extended batch through. Mirrors <c>enum llama_process_type</c>.
/// </summary>
internal enum LlamaProcessType : int
{
    /// <summary>The encoder, without touching the key/value memory (<c>LLAMA_PROCESS_TYPE_ENCODE</c>).</summary>
    Encode = 0,

    /// <summary>The decoder (<c>LLAMA_PROCESS_TYPE_DECODE</c>).</summary>
    Decode = 1,
}
