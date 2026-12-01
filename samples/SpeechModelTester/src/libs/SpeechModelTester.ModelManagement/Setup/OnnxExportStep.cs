using System;
using System.Threading;
using System.Threading.Tasks;
using CodeBrix.Ollama.ModelManager;

namespace SpeechModelTester.ModelManagement;

/// <summary>
/// A setup step that exports one of the model's original repositories to ONNX with the store's
/// <see cref="IModelStore.ExportToOnnxAsync"/>, for the managed interpreter to run - for Maya1, the SNAC
/// 24 kHz decoder through <see cref="ExportRoute.SnacDecoder"/>; for VoxCPM2, the whole model through
/// <see cref="ExportRoute.VoxCpm2"/> at int8. Both routes are managed code and start no Python.
/// </summary>
/// <remarks>
/// The result is stored under <see cref="DerivedModelNames.For"/>, which keeps the pinned commit. The store's
/// own default output name would REPLACE the tag with "onnx" and lose the commit, which is why the name is
/// always passed.
/// </remarks>
public sealed class OnnxExportStep : ISetupStep
{
    private readonly ExportRoute _route;
    private readonly string _suffix;
    private readonly string _description;
    private readonly Action<ExportOptions> _configure;

    /// <summary>
    /// Describes an export.
    /// </summary>
    /// <param name="sourceRole">The role of the repository to export, for example <see cref="ComponentRoles.AudioCodec"/>.</param>
    /// <param name="outputRole">The role of the result, for example <see cref="ComponentRoles.AudioCodecOnnx"/>.</param>
    /// <param name="route">The export route, for example <see cref="ExportRoute.SnacDecoder"/>.</param>
    /// <param name="description">
    /// A few words a person is shown about the result, or <see langword="null"/> for
    /// "&lt;repository&gt; exported to ONNX".
    /// </param>
    /// <param name="suffix">What the result's tag adds to the commit; <see cref="DerivedModelNames.OnnxSuffix"/> when omitted.</param>
    /// <param name="configure">
    /// Sets what a model needs beyond the route - a precision, for example - or <see langword="null"/> for the
    /// route's defaults. The route, the output name and whether to replace an existing model are the step's,
    /// and are set again after it.
    /// </param>
    /// <exception cref="ArgumentException">A role is blank.</exception>
    public OnnxExportStep(
        string sourceRole,
        string outputRole,
        ExportRoute route,
        string description = null,
        string suffix = DerivedModelNames.OnnxSuffix,
        Action<ExportOptions> configure = null)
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
        _route = route;
        _description = string.IsNullOrWhiteSpace(description) ? null : description;
        _suffix = suffix;
        _configure = configure;
    }

    /// <inheritdoc />
    public string SourceRole { get; }

    /// <inheritdoc />
    public string OutputRole { get; }

    /// <summary>Gets the export route.</summary>
    public ExportRoute Route
    {
        get { return _route; }
    }

    /// <inheritdoc />
    public DerivedModel Plan(SpeechModelDefinition model)
    {
        ArgumentNullException.ThrowIfNull(model);
        PinnedRepository source = SetupSteps.RequireSource(model, SourceRole);
        return new DerivedModel(
            OutputRole,
            DerivedModelNames.For(source, _suffix),
            source.StoreName,
            _description ?? source.Repository + " exported to ONNX");
    }

    /// <inheritdoc />
    public async Task RunAsync(ModelSetupContext context, DerivedModel output, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(context);
        ArgumentNullException.ThrowIfNull(output);
        IModelStore store = SetupSteps.RequireStore(context);

        var options = new ExportOptions();
        _configure?.Invoke(options);
        options.Route = _route;
        options.OutputName = output.StoreName;
        options.Overwrite = SetupSteps.ReplacesBrokenCopy(context, output);

        string step = "exporting " + output.SourceStoreName + " to ONNX (" + _route
            + (string.Equals(options.Precision, ExportOptions.DefaultPrecision, StringComparison.OrdinalIgnoreCase)
                ? string.Empty
                : ", " + options.Precision)
            + ")";
        ExportResult result = await store
            .ExportToOnnxAsync(output.SourceStoreName, options, context.CreateStoreProgress(step), cancellationToken)
            .ConfigureAwait(false);

        context.Report(step, result == null
            ? "stored as " + output.StoreName
            : "stored as " + result.Name + ": " + string.Join(", ", result.Files));
    }
}
