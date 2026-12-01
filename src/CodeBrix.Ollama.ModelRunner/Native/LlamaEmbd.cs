using System.Runtime.InteropServices;

namespace CodeBrix.Ollama.ModelRunner; //was previously: ggml-org/llama.cpp include/llama.h;

/// <summary>
/// Rows of input embeddings handed to an extended batch: <c>struct llama_embd</c>, field for field.
/// </summary>
/// <remarks>
/// <c>llama_batch_ext_add_embd</c> COPIES the floats into the batch, so the memory behind <see cref="Data"/>
/// only has to live for the duration of that call. 24 bytes on a 64-bit platform.
/// </remarks>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct LlamaEmbd
{
    /// <summary>The floats: <see cref="NRows"/> rows of <see cref="NEmbd"/> each.</summary>
    public float* Data;

    /// <summary>How many rows <see cref="Data"/> holds. One per batch entry.</summary>
    public nuint NRows;

    /// <summary>How many floats one row has: the model's input width.</summary>
    public nuint NEmbd;
}
