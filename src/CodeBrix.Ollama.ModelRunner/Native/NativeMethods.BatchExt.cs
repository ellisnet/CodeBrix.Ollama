using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace CodeBrix.Ollama.ModelRunner; //was previously: ggml-org/llama.cpp include/llama.h and src/llama-ext.h;

/// <summary>
/// The extended batch - the opaque <c>llama_batch_ext</c> that b12891 introduced beside the deprecated
/// <c>llama_batch</c> - and <c>llama_process</c>, which runs it; plus the two token-embedding getters of
/// <c>src/llama-ext.h</c>. Only what decoding rows of input embeddings needs is bound.
/// </summary>
/// <remarks>
/// <para>
/// WHY THE EXTENDED BATCH. A model with interleaved multimodal rotary embedding (<c>LLAMA_ROPE_TYPE_IMROPE</c>,
/// Qwen3-TTS's talker among them) needs FOUR positions per embedding row, which the old <c>llama_batch</c>
/// cannot carry per entry; <c>llama_batch_ext_set_pos</c> takes them as an array. The batch holds at most
/// <c>llama_n_batch</c> entries, copies every embedding it is given, and is owned by the caller
/// (<see cref="SafeLlamaBatchExtHandle"/>).
/// </para>
/// <para>
/// THE TWO GETTERS ARE PATCHED IN. Upstream declares <c>llama_model_get_tok_embd</c> and
/// <c>llama_model_get_tok_embd_rows</c> <c>LLAMA_API</c> in a C++ header without <c>extern "C"</c>, so their
/// symbols are mangled and the library's <c>llama_*</c> export list never matched them.
/// llama-native-tools/patches/001-export-tok-embd-rows.patch gives them C linkage; a native built without
/// that patch fails its gate's smoke test on them, and a call here would end in
/// <see cref="EntryPointNotFoundException"/>.
/// </para>
/// </remarks>
internal static unsafe partial class NativeMethods
{
    /// <summary>Creates an empty extended batch sized for a context: at most <c>llama_n_batch(ctx)</c> entries.</summary>
    [LibraryImport(NativeLibraryLoader.LibraryName)]
    [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
    internal static partial IntPtr llama_batch_ext_init(IntPtr ctx);

    /// <summary>Releases an extended batch.</summary>
    [LibraryImport(NativeLibraryLoader.LibraryName)]
    [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
    internal static partial void llama_batch_ext_free(IntPtr batch);

    /// <summary>Empties an extended batch so it can be filled again.</summary>
    [LibraryImport(NativeLibraryLoader.LibraryName)]
    [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
    internal static partial void llama_batch_ext_clear(IntPtr batch);

    /// <summary>
    /// Adds one entry whose input is an embedding row, copied; its positions are set separately. Returns the
    /// entry's index, or -1 (full), -2 (invalid embedding, e.g. the wrong width) or -3 (invalid sequence).
    /// </summary>
    [LibraryImport(NativeLibraryLoader.LibraryName)]
    [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
    internal static partial int llama_batch_ext_add_embd(IntPtr batch, int seqId, LlamaEmbd embd);

    /// <summary>
    /// Sets an entry's positions: one for a token entry, <c>n_pos_per_embd</c> for an embedding entry of an
    /// M-RoPE model (in the order t, y, x, z). False when the index is wrong.
    /// </summary>
    [LibraryImport(NativeLibraryLoader.LibraryName)]
    [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
    [return: MarshalAs(UnmanagedType.U1)]
    internal static partial bool llama_batch_ext_set_pos(IntPtr batch, int idx, int* pos);

    /// <summary>Asks for an entry's logits (and, the engine says, equivalently its embedding). False when the index is wrong.</summary>
    [LibraryImport(NativeLibraryLoader.LibraryName)]
    [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
    [return: MarshalAs(UnmanagedType.U1)]
    internal static partial bool llama_batch_ext_set_output_logits(IntPtr batch, int idx, [MarshalAs(UnmanagedType.U1)] bool value);

    /// <summary>Runs an extended batch; the return values are <c>llama_decode</c>'s (0 success, 1 no slot, 2 aborted, negative errors).</summary>
    [LibraryImport(NativeLibraryLoader.LibraryName)]
    [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
    internal static partial int llama_process(IntPtr ctx, LlamaProcessType type, IntPtr batch);

    /// <summary>
    /// Copies the whole token-embedding table out as F32 (<c>n_embd * n_vocab</c> floats), or with a null
    /// <paramref name="out"/> returns that count. Zero on error. Exported by patch 001.
    /// </summary>
    [LibraryImport(NativeLibraryLoader.LibraryName)]
    [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
    internal static partial uint llama_model_get_tok_embd(IntPtr model, float* @out);

    /// <summary>
    /// Copies the token-embedding rows of the given tokens, in order, dequantized to F32
    /// (<c>nTokens * n_embd</c> floats). Returns the floats written, or zero on error - a token outside the
    /// table included. Exported by patch 001.
    /// </summary>
    [LibraryImport(NativeLibraryLoader.LibraryName)]
    [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
    internal static partial uint llama_model_get_tok_embd_rows(IntPtr model, int* tokens, uint nTokens, float* @out);
}
