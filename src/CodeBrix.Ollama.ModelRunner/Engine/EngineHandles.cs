using System;

namespace CodeBrix.Ollama.ModelRunner;

/// <summary>
/// The native handles of one loaded model, as a driver working on the model's worker thread sees them.
/// </summary>
/// <remarks>
/// Handed out only inside work that <see cref="RunningModel"/> runs on its worker thread, and only valid there
/// and only for that call: the model may be disposed as soon as it returns. Nothing here may be freed by the
/// receiver - the model owns all of it.
/// </remarks>
internal readonly struct EngineHandles
{
    /// <summary>Creates the view.</summary>
    /// <param name="model">The <c>llama_model</c>.</param>
    /// <param name="context">The <c>llama_context</c>.</param>
    /// <param name="vocab">The model's <c>llama_vocab</c>.</param>
    /// <param name="contextLength">The context's per-sequence length.</param>
    /// <param name="batchLength">The context's logical batch size: the most entries one batch may hold.</param>
    internal EngineHandles(IntPtr model, IntPtr context, IntPtr vocab, int contextLength, int batchLength)
    {
        Model = model;
        Context = context;
        Vocab = vocab;
        ContextLength = contextLength;
        BatchLength = batchLength;
    }

    /// <summary>The <c>llama_model</c>.</summary>
    internal IntPtr Model { get; }

    /// <summary>The <c>llama_context</c>.</summary>
    internal IntPtr Context { get; }

    /// <summary>The model's <c>llama_vocab</c>.</summary>
    internal IntPtr Vocab { get; }

    /// <summary>The context's per-sequence length: the most positions one sequence may reach.</summary>
    internal int ContextLength { get; }

    /// <summary>The context's logical batch size: the most entries one batch may hold.</summary>
    internal int BatchLength { get; }
}
