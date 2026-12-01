using System;
using System.Collections.Generic;
using System.IO;
using System.Reflection;
using System.Threading;
using System.Threading.Tasks;
using CodeBrix.Ollama.ModelManager;

namespace SpeechModelTester.ModelManagement.Tests;

/// <summary>
/// An <see cref="IModelStore"/> that converts and exports nothing: it records each ConvertToGgufAsync and
/// ExportToOnnxAsync call - the source, the options, the temporary directory at the time - plays one
/// progress report through the sink it was handed, and then does what the test says (by default, tells the
/// test the output is written). Every other member of the store refuses, because a setup has no business
/// calling it.
/// </summary>
/// <remarks>
/// It is a <see cref="DispatchProxy"/> so that it implements the store's whole interface without spelling
/// every member out, and keeps compiling when the interface grows.
/// </remarks>
public class RecordingModelStore : DispatchProxy
{
    /// <summary>Gets every conversion and export, in the order they were asked for.</summary>
    public List<StoreCall> Calls { get; } = new List<StoreCall>();

    /// <summary>
    /// Gets or sets what happens when a call has been recorded: return to let it succeed, throw to make it
    /// fail. The default does nothing, so a test usually marks the output present here.
    /// </summary>
    public Action<StoreCall> OnCall { get; set; }

    /// <summary>
    /// Gets or sets what a conversion answers. ConvertResult has no public constructor, so the default is
    /// <see langword="null"/> (which a setup reports without numbers); <see cref="StoreResults.Convert"/> makes one.
    /// </summary>
    public ConvertResult ConvertResult { get; set; }

    /// <summary>Gets or sets the files an export answers that it wrote; by default the SNAC bundle's two.</summary>
    public IReadOnlyList<string> ExportFiles { get; set; } = new[] { "snac_decoder.json", "snac_decoder.onnx" };

    /// <summary>
    /// Creates a recording store.
    /// </summary>
    /// <param name="store">The store, as the setup sees it.</param>
    /// <returns>The recorder behind it.</returns>
    public static RecordingModelStore Create(out IModelStore store)
    {
        store = Create<IModelStore, RecordingModelStore>();
        return (RecordingModelStore)(object)store;
    }

    /// <inheritdoc />
    protected override object Invoke(MethodInfo targetMethod, object[] args)
    {
        switch (targetMethod?.Name)
        {
            case nameof(IModelStore.ConvertToGgufAsync):
                return ConvertAsync(
                    (string)args[0], (ConvertOptions)args[1], (IProgress<PullProgress>)args[2], (CancellationToken)args[3]);
            case nameof(IModelStore.ExportToOnnxAsync):
                return ExportAsync(
                    (string)args[0], (ExportOptions)args[1], (IProgress<PullProgress>)args[2], (CancellationToken)args[3]);
            case nameof(IDisposable.Dispose):
                return null;
            default:
                throw new NotSupportedException(targetMethod?.Name + " is not something a setup calls.");
        }
    }

    private async Task<ConvertResult> ConvertAsync(
        string name, ConvertOptions options, IProgress<PullProgress> progress, CancellationToken cancellationToken)
    {
        var call = new StoreCall(name, options?.OutputName, options?.Overwrite ?? false, options, null, Path.GetTempPath());
        Record(call, progress, "writing gguf", cancellationToken);
        await Task.Yield();

        return ConvertResult;
    }

    private async Task<ExportResult> ExportAsync(
        string name, ExportOptions options, IProgress<PullProgress> progress, CancellationToken cancellationToken)
    {
        var call = new StoreCall(name, options?.OutputName, options?.Overwrite ?? false, null, options, Path.GetTempPath());
        Record(call, progress, "exporting", cancellationToken);
        await Task.Yield();

        return new ExportResult(
            options?.OutputName,
            ExportFiles,
            "CodeBrix.Ollama.ModelManager",
            "test",
            options?.Route ?? ExportRoute.Auto);
    }

    private void Record(StoreCall call, IProgress<PullProgress> progress, string status, CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        Calls.Add(call);
        progress?.Report(new PullProgress(status, null, 100L, 50L));
        OnCall?.Invoke(call);
    }
}

/// <summary>One conversion or export a <see cref="RecordingModelStore"/> was asked for.</summary>
/// <param name="Source">The name of the model converted or exported.</param>
/// <param name="OutputName">The output name it was asked to store the result under.</param>
/// <param name="Overwrite">Whether it was allowed to replace a model of that name.</param>
/// <param name="Convert">The conversion's options, or <see langword="null"/> for an export.</param>
/// <param name="Export">The export's options, or <see langword="null"/> for a conversion.</param>
/// <param name="TempPath">The temporary directory .NET reported during the call.</param>
public sealed record StoreCall(
    string Source,
    string OutputName,
    bool Overwrite,
    ConvertOptions Convert,
    ExportOptions Export,
    string TempPath);
