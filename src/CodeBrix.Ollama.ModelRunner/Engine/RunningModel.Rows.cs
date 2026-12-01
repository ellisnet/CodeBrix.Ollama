using System;
using System.Collections.Generic;
using System.Threading;
using System.Threading.Tasks;

namespace CodeBrix.Ollama.ModelRunner;

/// <summary>
/// The embedding-row half of the engine: for a driver whose model is fed rows of floats rather than token ids
/// and whose generation loop is its own - Qwen3-TTS's talker, which takes sums of embedding rows and is fed
/// back a row made by a second network after every step.
/// </summary>
/// <remarks>
/// <para>
/// WHAT IT GIVES A DRIVER: the model's own worker thread, with the native handles (<see cref="EngineHandles"/>)
/// inside each piece of work; the request gate for the length of one whole multi-step request, taken without
/// waiting so that a busy model refuses rather than queues, exactly as a generation does; the abort flag,
/// cleared at the start and wired to the caller's token so a long batch can be stopped part way; the same
/// mapping of a failed batch onto exceptions as the token loop's; and a place to hang native resources the
/// driver creates beside the model (a libmtmd context, which points into the model) so that they are released
/// on the worker, after the request gate has been taken and before the context and the model are.
/// </para>
/// <para>
/// WHAT IT DOES NOT DO is anything about tokens: a request through here is not recorded in the prefix cache,
/// and <see cref="ClearRowsMemoryOnWorker"/> forgets the cache's record of the previous one, because rows
/// written into the memory are not tokens any later prompt could reuse.
/// </para>
/// </remarks>
internal sealed partial class RunningModel
{
    private readonly List<IDisposable> attachments = new List<IDisposable>();

    /// <summary>The model's native handles, for work already running on the worker thread.</summary>
    private EngineHandles Handles => new EngineHandles(model, context, vocab, contextLength, batchLength);

    /// <summary>
    /// Runs one piece of set-up work on the worker thread, outside any request: what a driver does once, at
    /// load, before anything else can reach the model.
    /// </summary>
    /// <typeparam name="T">The result type.</typeparam>
    /// <param name="work">The work, which runs on the worker thread with the model's handles.</param>
    /// <returns>The result.</returns>
    /// <exception cref="ObjectDisposedException">The model has been disposed.</exception>
    internal Task<T> SetUpOnWorkerAsync<T>(Func<EngineHandles, T> work)
    {
        if (work == null) throw new ArgumentNullException(nameof(work));
        ThrowIfDisposed();

        return worker.RunAsync(() =>
        {
            ThrowIfDisposed();
            EngineLog.Clear();
            return work(Handles);
        });
    }

    /// <summary>
    /// Hands a native resource to the model: it is disposed on the worker thread when the model is, after the
    /// request gate has been taken (so no request is using it) and before the context and the weights. Must be
    /// called on the worker thread - from inside <see cref="SetUpOnWorkerAsync{T}"/>.
    /// </summary>
    /// <param name="resource">The resource. Resources are disposed in the reverse of the order they were attached.</param>
    internal void AttachOnWorker(IDisposable resource)
    {
        if (resource == null) throw new ArgumentNullException(nameof(resource));
        attachments.Add(resource);
    }

    /// <summary>
    /// Runs one whole request that takes several trips to the worker, holding the request gate throughout: the
    /// gate is taken without waiting - a busy model refuses with <see cref="InferenceException"/> - the abort
    /// flag is cleared, and the caller's token is wired to it for the length of the request.
    /// </summary>
    /// <typeparam name="T">The result type.</typeparam>
    /// <param name="body">The request; it reaches the worker through <see cref="RunRowsAsync{T}"/>.</param>
    /// <param name="cancellationToken">The caller's token.</param>
    /// <returns>The request's result.</returns>
    /// <exception cref="InferenceException">The model is already in use.</exception>
    /// <exception cref="ObjectDisposedException">The model has been disposed.</exception>
    internal async Task<T> RunExclusiveAsync<T>(Func<Task<T>> body, CancellationToken cancellationToken)
    {
        if (body == null) throw new ArgumentNullException(nameof(body));
        ThrowIfDisposed();

        if (!await gate.WaitAsync(0, cancellationToken).ConfigureAwait(false))
        {
            throw new InferenceException(
                "This model is already in use. A second request is refused rather than queued; await the first, or "
                + "load another model instance to run concurrently.");
        }

        try
        {
            ThrowIfDisposed();
            abort.Reset();

            using (cancellationToken.Register(RaiseAbort))
            {
                return await body().ConfigureAwait(false);
            }
        }
        finally
        {
            gate.Release();
        }
    }

    /// <summary>
    /// Runs one step of a request on the worker thread, after checking that the model is still loaded and the
    /// request not cancelled. Only from inside <see cref="RunExclusiveAsync{T}"/>.
    /// </summary>
    /// <typeparam name="T">The result type.</typeparam>
    /// <param name="work">The step, which runs on the worker thread with the model's handles.</param>
    /// <param name="cancellationToken">The request's token.</param>
    /// <returns>The step's result.</returns>
    internal Task<T> RunRowsAsync<T>(Func<EngineHandles, T> work, CancellationToken cancellationToken)
    {
        if (work == null) throw new ArgumentNullException(nameof(work));

        return worker.RunAsync(() =>
        {
            ThrowIfDisposed();
            cancellationToken.ThrowIfCancellationRequested();
            EngineLog.Clear();
            return work(Handles);
        });
    }

    /// <summary>
    /// On the worker thread: drops everything the context's memory holds, and the prefix cache's record of it.
    /// Rows decoded through here are not tokens, so the record must not survive them.
    /// </summary>
    internal void ClearRowsMemoryOnWorker()
    {
        ClearMemoryOnWorker();
    }

    /// <summary>
    /// On the worker thread: runs an extended batch through the decoder and turns a failure into the same
    /// exceptions a token decode raises - an abort into cancellation or <see cref="ObjectDisposedException"/>,
    /// a full context and an invalid batch into <see cref="InferenceException"/> - after dropping whatever a
    /// failed batch left in the memory.
    /// </summary>
    /// <param name="batchExt">The rendered <c>llama_batch_ext</c>.</param>
    /// <param name="cancellationToken">The request's token.</param>
    internal void ProcessRowsOnWorker(IntPtr batchExt, CancellationToken cancellationToken)
    {
        EndDecodeOnWorker(NativeMethods.llama_process(context, LlamaProcessType.Decode, batchExt), cancellationToken);
    }

    /// <summary>Disposes the attached resources, newest first, on the worker thread.</summary>
    private void ReleaseAttachmentsOnWorker()
    {
        for (int i = attachments.Count - 1; i >= 0; i--)
        {
            try
            {
                attachments[i].Dispose();
            }
            catch (Exception)
            {
                // Unloading is best effort, as in ReleaseOnWorker: the model and the context still have to go.
            }
        }

        attachments.Clear();
    }
}
