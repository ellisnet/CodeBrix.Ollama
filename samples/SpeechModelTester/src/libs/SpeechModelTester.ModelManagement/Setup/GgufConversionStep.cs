using System;
using System.Globalization;
using System.Threading;
using System.Threading.Tasks;
using CodeBrix.Ollama.ModelManager;

namespace SpeechModelTester.ModelManagement;

/// <summary>
/// A setup step that converts one of the model's original repositories - a transformers checkpoint, as the
/// publisher keeps it - to GGUF with the store's own managed conversion (<see cref="IModelStore.ConvertToGgufAsync"/>),
/// for the native engine to run. Nothing is installed and no Python is started.
/// </summary>
/// <remarks>
/// The result is stored under <see cref="DerivedModelNames.For"/>, which keeps the pinned commit, so a new
/// pin never finds an old conversion and mistakes it for its own. While the step runs the process's
/// temporary directory is the setup's scratch folder on the store's own volume (see
/// <see cref="ModelSetupContext.ScratchDirectory"/>), which is where the conversion lays the checkpoint out.
/// </remarks>
public sealed class GgufConversionStep : ISetupStep
{
    private readonly string _suffix;
    private readonly string _description;
    private readonly Action<ConvertOptions> _configure;

    /// <summary>
    /// Describes a conversion.
    /// </summary>
    /// <param name="sourceRole">The role of the repository to convert, for example <see cref="ComponentRoles.SpeechModel"/>.</param>
    /// <param name="outputRole">The role of the result, for example <see cref="ComponentRoles.SpeechModelGguf"/>.</param>
    /// <param name="description">
    /// A few words a person is shown about the result, or <see langword="null"/> for
    /// "&lt;model&gt; converted to GGUF".
    /// </param>
    /// <param name="suffix">What the result's tag adds to the commit; <see cref="DerivedModelNames.GgufSuffix"/> when omitted.</param>
    /// <param name="configure">
    /// Sets what a model needs beyond the defaults - an architecture, added special tokens - or
    /// <see langword="null"/> for the defaults, which read everything from the checkpoint's own files. The
    /// output name and whether to replace an existing model are the step's, and are set again after it.
    /// </param>
    /// <exception cref="ArgumentException">A role is blank.</exception>
    public GgufConversionStep(
        string sourceRole,
        string outputRole,
        string description = null,
        string suffix = DerivedModelNames.GgufSuffix,
        Action<ConvertOptions> configure = null)
    {
        if (string.IsNullOrWhiteSpace(sourceRole))
        {
            throw new ArgumentException("A source role is required.", nameof(sourceRole));
        }
        if (string.IsNullOrWhiteSpace(outputRole))
        {
            throw new ArgumentException("An output role is required.", nameof(outputRole));
        }

        SourceRole = sourceRole;
        OutputRole = outputRole;
        _description = string.IsNullOrWhiteSpace(description) ? null : description;
        _suffix = suffix;
        _configure = configure;
    }

    /// <inheritdoc />
    public string SourceRole { get; }

    /// <inheritdoc />
    public string OutputRole { get; }

    /// <inheritdoc />
    public DerivedModel Plan(SpeechModelDefinition model)
    {
        ArgumentNullException.ThrowIfNull(model);
        PinnedRepository source = SetupSteps.RequireSource(model, SourceRole);
        return new DerivedModel(
            OutputRole,
            DerivedModelNames.For(source, _suffix),
            source.StoreName,
            _description ?? model.DisplayName + " converted to GGUF");
    }

    /// <inheritdoc />
    public async Task RunAsync(ModelSetupContext context, DerivedModel output, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(context);
        ArgumentNullException.ThrowIfNull(output);
        IModelStore store = SetupSteps.RequireStore(context);

        var options = new ConvertOptions();
        _configure?.Invoke(options);
        options.OutputName = output.StoreName;
        options.Overwrite = SetupSteps.ReplacesBrokenCopy(context, output);

        string step = "converting " + output.SourceStoreName + " to GGUF";
        ConvertResult result = await store
            .ConvertToGgufAsync(output.SourceStoreName, options, context.CreateStoreProgress(step), cancellationToken)
            .ConfigureAwait(false);

        context.Report(step, result == null ? "stored as " + output.StoreName : DescribeResult(result));
    }

    /// <summary>
    /// What a finished conversion wrote, in one line: the name, the tensors, the type and the size - and, for a
    /// model written as two files (Qwen3-TTS), the projector's tensors and size as well.
    /// </summary>
    /// <param name="result">The store's result.</param>
    /// <returns>For example "stored as hf.co/...-gguf: 311 tensors, BF16, 3.47 GB; projector 456 tensors, 676.5 MB (read as Qwen3Tts)".</returns>
    internal static string DescribeResult(ConvertResult result)
    {
        ArgumentNullException.ThrowIfNull(result);
        string text = "stored as " + result.Name + ": " + result.TensorCount.ToString("N0", CultureInfo.InvariantCulture)
            + " tensors, " + result.TypeWritten + ", " + SetupSteps.DescribeBytes(result.OutputBytes);
        if (result.ProjectorTensorCount > 0 || result.ProjectorBytes > 0L)
        {
            text += "; projector " + result.ProjectorTensorCount.ToString("N0", CultureInfo.InvariantCulture)
                + " tensors, " + SetupSteps.DescribeBytes(result.ProjectorBytes);
        }

        return text + " (read as " + result.Architecture + ")";
    }
}
