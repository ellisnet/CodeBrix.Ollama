using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace CodeBrix.Ollama.ModelRunner; //was previously: ggml-org/llama.cpp tools/mtmd/mtmd.h;

/// <summary>
/// The libmtmd entry points the Qwen3-TTS driver uses: a context over a projector file, what it says about the
/// audio it generates, and the low-level generation API - a seeded generation state and one step at a time.
/// </summary>
/// <remarks>
/// <para>
/// libmtmd is compiled into codebrix_llama (from llama.cpp b12891) and its C API is exported beside llama_*.
/// Upstream marks the audio-generation half "EXPERIMENTAL ... subjected to breaking changes"; this binding
/// therefore covers only what one driver needs, and every structure it passes is checked against the C
/// compiler's layout by the tests.
/// </para>
/// <para>
/// THE HELPER IS NOT USED. mtmd-helper's Qwen3-TTS pipeline builds the reference's Base layout only - no voice
/// description (instruct) block, no "auto" language - and copies the whole token-embedding table to F32
/// (about 1.27 GB for the 1.7B models). The driver builds the VoiceDesign layout itself and drives these
/// low-level calls, the way the helper does internally.
/// </para>
/// <para>
/// THREADING. <c>mtmd_gen_audio_process</c> is thread-safe across generation states (it takes the context's
/// compute mutex); the driver still makes every call on the model's worker thread, beside the llama context.
/// </para>
/// </remarks>
internal static unsafe partial class NativeMethods
{
    /// <summary>The default context parameters: GPU on, timings printed, four threads, the default marker, warm-up on.</summary>
    [LibraryImport(NativeLibraryLoader.LibraryName)]
    [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
    internal static partial MtmdContextParams mtmd_context_params_default();

    /// <summary>
    /// Loads a projector file against a loaded text model and creates a context over it; zero on failure (the
    /// reason is in the log). The text model must outlive the context.
    /// </summary>
    [LibraryImport(NativeLibraryLoader.LibraryName, StringMarshalling = StringMarshalling.Utf8)]
    [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
    internal static partial IntPtr mtmd_init_from_file(string mmprojFname, IntPtr textModel, MtmdContextParams ctxParams);

    /// <summary>Releases a context. Every generation state created over it must be released first.</summary>
    [LibraryImport(NativeLibraryLoader.LibraryName)]
    [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
    internal static partial void mtmd_free(IntPtr ctx);

    /// <summary>Whether the projector has an audio encoder - for Qwen3-TTS, the Base checkpoints' speaker encoder.</summary>
    [LibraryImport(NativeLibraryLoader.LibraryName)]
    [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
    [return: MarshalAs(UnmanagedType.U1)]
    internal static partial bool mtmd_support_audio(IntPtr ctx);

    /// <summary>Which audio-generation pipeline the projector runs, at what rate and on how many channels.</summary>
    [LibraryImport(NativeLibraryLoader.LibraryName)]
    [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
    internal static partial MtmdGenAudioInfo mtmd_gen_audio_get_info(IntPtr ctx);

    /// <summary>The default generation-state parameters: a random seed (<see cref="uint.MaxValue"/>).</summary>
    [LibraryImport(NativeLibraryLoader.LibraryName)]
    [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
    internal static partial MtmdGenStateParams mtmd_gen_state_params_default();

    /// <summary>Creates a generation state - decoder state and random stream - over a context; zero when the projector generates no audio.</summary>
    [LibraryImport(NativeLibraryLoader.LibraryName)]
    [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
    internal static partial IntPtr mtmd_gen_state_init(IntPtr ctx, MtmdGenStateParams stateParams);

    /// <summary>Releases a generation state.</summary>
    [LibraryImport(NativeLibraryLoader.LibraryName)]
    [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
    internal static partial void mtmd_gen_state_free(IntPtr state);

    /// <summary>Clears a generation state's decoder state (a cold start) and keeps its random stream.</summary>
    [LibraryImport(NativeLibraryLoader.LibraryName)]
    [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
    internal static partial void mtmd_gen_state_reset(IntPtr state);

    /// <summary>
    /// The step defaults the loaded pipeline is tuned for - for Qwen3-TTS a GEN_CODE step with top-k 50,
    /// top-p 1.0 and temperature 0.9. The context must not be null: the function reads it unconditionally.
    /// </summary>
    [LibraryImport(NativeLibraryLoader.LibraryName)]
    [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
    internal static partial MtmdGenInp mtmd_gen_inp_default(IntPtr ctx);

    /// <summary>
    /// Runs one step and updates the state in place; zero on success, non-zero on failure (the reason is in the
    /// log). The output's pointers stay valid until the next call with the same state.
    /// </summary>
    [LibraryImport(NativeLibraryLoader.LibraryName)]
    [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
    internal static partial int mtmd_gen_audio_process(IntPtr ctx, IntPtr state, MtmdGenInp* inp, MtmdGenOut* @out);

    /// <summary>
    /// Routes every later libmtmd and mtmd-helper log line to a callback; null sends them to standard error.
    /// Global state, set once by <see cref="NativeLog"/>.
    /// </summary>
    [LibraryImport(NativeLibraryLoader.LibraryName)]
    [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
    internal static partial void mtmd_helper_log_set(delegate* unmanaged[Cdecl]<GgmlLogLevel, byte*, void*, void> logCallback, void* userData);
}
