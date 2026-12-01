using System;
using Microsoft.Win32.SafeHandles;

namespace CodeBrix.Ollama.ModelRunner;

/// <summary>
/// Owns an extended batch and releases it with <c>llama_batch_ext_free</c>.
/// </summary>
/// <remarks>
/// A batch is sized for the context it was created from, but holds no pointer the context frees, so the order
/// of the two releases does not matter; the driver releases it first anyway.
/// </remarks>
internal sealed class SafeLlamaBatchExtHandle : SafeHandleZeroOrMinusOneIsInvalid
{
    /// <summary>Creates an unowned, invalid handle for the runtime to fill in.</summary>
    public SafeLlamaBatchExtHandle() : base(true)
    {
    }

    /// <summary>Takes ownership of a batch pointer.</summary>
    /// <param name="batch">The pointer returned by <c>llama_batch_ext_init</c>.</param>
    public SafeLlamaBatchExtHandle(IntPtr batch) : base(true)
    {
        SetHandle(batch);
    }

    /// <inheritdoc />
    protected override bool ReleaseHandle()
    {
        NativeMethods.llama_batch_ext_free(handle);
        SetHandle(IntPtr.Zero);
        return true;
    }
}
