using System;

namespace CodeBrix.Ollama.ModelRunner;

/// <summary>
/// The native resources a Qwen3-TTS driver keeps beside its talker: the libmtmd context over the projector,
/// the extended batch the talker's rows are decoded with, and the generation state of the synthesis in
/// progress. Attached to the <see cref="RunningModel"/>, which releases it on its worker thread, before the
/// context and the model, when it is disposed.
/// </summary>
/// <remarks>
/// Every member is touched only on the model's worker thread. The release order is the one libmtmd needs: the
/// generation state before the context it was created over, and the context before the llama model it points
/// into (which the running model guarantees by releasing attachments first).
/// </remarks>
internal sealed class Qwen3TtsNative : IDisposable
{
    private SafeMtmdGenStateHandle state;

    /// <summary>Takes ownership of the projector's context and the batch.</summary>
    /// <param name="context">The libmtmd context.</param>
    /// <param name="batch">The extended batch.</param>
    internal Qwen3TtsNative(SafeMtmdContextHandle context, SafeLlamaBatchExtHandle batch)
    {
        Context = context ?? throw new ArgumentNullException(nameof(context));
        Batch = batch ?? throw new ArgumentNullException(nameof(batch));
    }

    /// <summary>The libmtmd context over the projector.</summary>
    internal SafeMtmdContextHandle Context { get; }

    /// <summary>The extended batch the talker's rows are decoded with.</summary>
    internal SafeLlamaBatchExtHandle Batch { get; }

    /// <summary>The generation state of the synthesis in progress, or zero between syntheses.</summary>
    internal IntPtr State => state == null ? IntPtr.Zero : state.DangerousGetHandle();

    /// <summary>
    /// Starts a synthesis's generation state from its seed: the code predictor's random stream and a cold
    /// code2wav decoder. Any state left over from a synthesis that did not end cleanly is released first.
    /// </summary>
    /// <param name="seed">The synthesis's seed; never <see cref="uint.MaxValue"/>.</param>
    /// <exception cref="InferenceException">libmtmd would not create the state.</exception>
    internal void BeginSynthesis(uint seed)
    {
        EndSynthesis();

        MtmdGenStateParams parameters = NativeMethods.mtmd_gen_state_params_default();
        parameters.Seed = seed;

        IntPtr raw = NativeMethods.mtmd_gen_state_init(Context.DangerousGetHandle(), parameters);
        if (raw == IntPtr.Zero)
        {
            throw new InferenceException(EngineLog.Describe("The projector would not create a generation state."));
        }

        state = new SafeMtmdGenStateHandle(raw);
    }

    /// <summary>Releases the synthesis's generation state, if there is one.</summary>
    internal void EndSynthesis()
    {
        SafeMtmdGenStateHandle current = state;
        state = null;
        if (current != null) current.Dispose();
    }

    /// <summary>Releases the state, the batch and the context, in that order.</summary>
    public void Dispose()
    {
        EndSynthesis();
        Batch.Dispose();
        Context.Dispose();
    }
}
