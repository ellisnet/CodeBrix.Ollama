using System;
using Microsoft.Win32.SafeHandles;

namespace CodeBrix.Ollama.ModelRunner;

/// <summary>
/// Owns a libmtmd generation state and releases it with <c>mtmd_gen_state_free</c>.
/// </summary>
/// <remarks>A state must be released before the context it was created over.</remarks>
internal sealed class SafeMtmdGenStateHandle : SafeHandleZeroOrMinusOneIsInvalid
{
    /// <summary>Creates an unowned, invalid handle for the runtime to fill in.</summary>
    public SafeMtmdGenStateHandle() : base(true)
    {
    }

    /// <summary>Takes ownership of a state pointer.</summary>
    /// <param name="state">The pointer returned by <c>mtmd_gen_state_init</c>.</param>
    public SafeMtmdGenStateHandle(IntPtr state) : base(true)
    {
        SetHandle(state);
    }

    /// <inheritdoc />
    protected override bool ReleaseHandle()
    {
        NativeMethods.mtmd_gen_state_free(handle);
        SetHandle(IntPtr.Zero);
        return true;
    }
}
