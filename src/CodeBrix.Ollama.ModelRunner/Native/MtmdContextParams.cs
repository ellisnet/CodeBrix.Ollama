using System.Runtime.InteropServices;

namespace CodeBrix.Ollama.ModelRunner; //was previously: ggml-org/llama.cpp tools/mtmd/mtmd.h;

/// <summary>
/// How a libmtmd context is created over a projector file: <c>struct mtmd_context_params</c>, field for field
/// and in header order.
/// </summary>
/// <remarks>
/// The C <c>bool</c> fields are single bytes held as <see cref="byte"/>, as in <see cref="LlamaContextParams"/>,
/// so the structure stays blittable. 96 bytes on a 64-bit platform. Start from
/// <c>mtmd_context_params_default()</c>: it sets the marker string and the token limits a zeroed structure
/// would leave wrong.
/// </remarks>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct MtmdContextParams
{
    /// <summary>Non-zero to run the projector's graphs on the accelerator (Metal on osx-arm64). Default 1.</summary>
    public byte UseGpu;

    /// <summary>A specific device (<c>ggml_backend_dev_t</c>), or null for the default one.</summary>
    public void* Device;

    /// <summary>Non-zero to log the time each encode takes. Default 1.</summary>
    public byte PrintTimings;

    /// <summary>CPU threads for the projector's graphs. Default 4.</summary>
    public int NThreads;

    /// <summary>Deprecated alias of <see cref="MediaMarker"/>; null.</summary>
    public byte* ImageMarker;

    /// <summary>The text that marks where media goes in a prompt; the library's own static string by default.</summary>
    public byte* MediaMarker;

    /// <summary>When the projector uses flash attention.</summary>
    public LlamaFlashAttnType FlashAttnType;

    /// <summary>Non-zero to run a warm-up pass after loading, which allocates the compute buffers. Default 1.</summary>
    public byte Warmup;

    /// <summary>Vision only: the fewest image tokens, or -1 for the file's value.</summary>
    public int ImageMinTokens;

    /// <summary>Vision only: the most image tokens, or -1 for the file's value.</summary>
    public int ImageMaxTokens;

    /// <summary>A per-tensor evaluation callback for the scheduler, or null.</summary>
    public delegate* unmanaged[Cdecl]<void*, byte, void*, byte> CbEval;

    /// <summary>The pointer handed back to <see cref="CbEval"/>.</summary>
    public void* CbEvalUserData;

    /// <summary>The largest number of output tokens in one media batch. Default 1024.</summary>
    public int BatchMaxTokens;

    /// <summary>Called with the load progress; returning false aborts the load. Null disables it.</summary>
    public delegate* unmanaged[Cdecl]<float, void*, byte> ProgressCallback;

    /// <summary>The pointer handed back to <see cref="ProgressCallback"/>.</summary>
    public void* ProgressCallbackUserData;
}
