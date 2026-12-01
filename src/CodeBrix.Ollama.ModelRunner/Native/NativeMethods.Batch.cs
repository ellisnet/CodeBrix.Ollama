using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace CodeBrix.Ollama.ModelRunner; //was previously: ggml-org/llama.cpp include/llama.h;

/// <summary>
/// The native entry points that allocate and release a decode batch.
/// </summary>
/// <remarks>
/// From llama.cpp b12891 all three are marked DEPRECATED in the header (use <c>llama_batch_ext_init</c> and
/// friends instead), together with <c>struct llama_batch</c> itself. They are still exported and unchanged in
/// shape, and <c>llama_decode</c> still takes a <c>llama_batch</c>; see <c>NativeMethods.Decode.cs</c>.
/// </remarks>
internal static unsafe partial class NativeMethods
{
    /// <summary>Wraps a token array as a single-sequence batch. A transitional helper; prefer building a batch.</summary>
    [LibraryImport(NativeLibraryLoader.LibraryName)]
    [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
    internal static partial LlamaBatch llama_batch_get_one(int* tokens, int nTokens);

    /// <summary>Allocates a batch on the heap. Every member is left uninitialized.</summary>
    [LibraryImport(NativeLibraryLoader.LibraryName)]
    [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
    internal static partial LlamaBatch llama_batch_init(int nTokens, int embd, int nSeqMax);

    /// <summary>Releases a batch allocated by <c>llama_batch_init</c>.</summary>
    [LibraryImport(NativeLibraryLoader.LibraryName)]
    [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
    internal static partial void llama_batch_free(LlamaBatch batch);
}
