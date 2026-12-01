namespace CodeBrix.Ollama.ModelRunner; //was previously: ggml-org/llama.cpp include/llama.h;


/// <summary>
/// Whether the rows of large tensors are read from the file on demand. Mirrors <c>enum llama_lazy_mode</c>.
/// </summary>
internal enum LlamaLazyMode : int
{
    /// <summary>Always read the whole tensor up front.</summary>
    Off = 0,

    /// <summary>Lazy only for the tensors the architecture marks that are larger than 4 GiB; needs a memory map.</summary>
    Auto = 1,

    /// <summary>Read the rows of every tensor the architecture marks on demand; needs a memory map.</summary>
    On = 2,
}
