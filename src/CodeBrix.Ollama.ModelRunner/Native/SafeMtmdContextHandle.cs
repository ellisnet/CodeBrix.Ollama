using System;
using Microsoft.Win32.SafeHandles;

namespace CodeBrix.Ollama.ModelRunner;

/// <summary>
/// Owns a libmtmd context and releases it with <c>mtmd_free</c>.
/// </summary>
/// <remarks>
/// A context is created over a loaded llama model and must be released before that model, and after every
/// generation state created over it (<see cref="SafeMtmdGenStateHandle"/>).
/// </remarks>
internal sealed class SafeMtmdContextHandle : SafeHandleZeroOrMinusOneIsInvalid
{
    /// <summary>Creates an unowned, invalid handle for the runtime to fill in.</summary>
    public SafeMtmdContextHandle() : base(true)
    {
    }

    /// <summary>Takes ownership of a context pointer.</summary>
    /// <param name="context">The pointer returned by <c>mtmd_init_from_file</c>.</param>
    public SafeMtmdContextHandle(IntPtr context) : base(true)
    {
        SetHandle(context);
    }

    /// <inheritdoc />
    protected override bool ReleaseHandle()
    {
        NativeMethods.mtmd_free(handle);
        SetHandle(IntPtr.Zero);
        return true;
    }
}
