using System;
using System.Collections.Generic;
using System.Globalization;
using System.Threading;
using System.Threading.Tasks;

namespace SpeechModelTester.ModelManagement;

/// <summary>
/// A model's one-time setup written as a list of steps, each of which writes one derived model - a GGUF
/// conversion, an ONNX export - from one of the model's original repositories. A model whose setup is only
/// that is ONE ENTRY in <see cref="ModelSetupRegistry.CreateDefault"/>.
/// </summary>
/// <remarks>
/// <para>
/// The plan is the steps' outputs, in order. <see cref="ModelPreparer"/> runs the setup only when one of them
/// is not in the store, and the setup then runs only the steps whose output is not there: a conversion that
/// finished before an export failed, or before Ctrl+C, is not done again.
/// </para>
/// <para>
/// Maya1's, for example, is two steps: maya-research/maya1 converted to GGUF, and the SNAC 24 kHz decoder
/// exported to ONNX through <see cref="CodeBrix.Ollama.ModelManager.ExportRoute.SnacDecoder"/>.
/// </para>
/// </remarks>
public sealed class DerivedModelSetup : IModelSetup
{
    private readonly IReadOnlyList<ISetupStep> _steps;

    /// <summary>
    /// Creates a setup.
    /// </summary>
    /// <param name="modelName">The model it prepares, as the catalogue spells it.</param>
    /// <param name="steps">The steps, in the order they run; at least one, and no two writing the same role.</param>
    /// <exception cref="ArgumentException">
    /// The model name is blank, there are no steps, or two steps write the same role.
    /// </exception>
    /// <exception cref="ArgumentNullException">The steps, or one of them, is <see langword="null"/>.</exception>
    public DerivedModelSetup(string modelName, params ISetupStep[] steps)
    {
        if (string.IsNullOrWhiteSpace(modelName))
        {
            throw new ArgumentException("A model name is required.", nameof(modelName));
        }
        ArgumentNullException.ThrowIfNull(steps);
        if (steps.Length == 0)
        {
            throw new ArgumentException("A setup needs at least one step.", nameof(steps));
        }

        var roles = new HashSet<string>(StringComparer.Ordinal);
        foreach (ISetupStep step in steps)
        {
            ArgumentNullException.ThrowIfNull(step, nameof(steps));
            if (!roles.Add(step.OutputRole))
            {
                throw new ArgumentException(
                    "Two steps of the setup for " + modelName + " write the role '" + step.OutputRole + "'.",
                    nameof(steps));
            }
        }

        ModelName = modelName;
        _steps = Array.AsReadOnly((ISetupStep[])steps.Clone());
    }

    /// <inheritdoc />
    public string ModelName { get; }

    /// <summary>Gets the steps, in the order they run.</summary>
    public IReadOnlyList<ISetupStep> Steps
    {
        get { return _steps; }
    }

    /// <inheritdoc />
    public IReadOnlyList<DerivedModel> PlanOutputs(SpeechModelDefinition model)
    {
        ArgumentNullException.ThrowIfNull(model);
        var outputs = new DerivedModel[_steps.Count];
        for (int index = 0; index < _steps.Count; index++)
        {
            outputs[index] = _steps[index].Plan(model);
        }

        return Array.AsReadOnly(outputs);
    }

    /// <inheritdoc />
    public async Task RunAsync(ModelSetupContext context, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(context);

        for (int index = 0; index < _steps.Count; index++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            ISetupStep step = _steps[index];
            DerivedModel output = context.FindOutput(step.OutputRole) ?? step.Plan(context.Acquired.Model);
            string label = "step " + (index + 1).ToString(CultureInfo.InvariantCulture) + " of "
                + _steps.Count.ToString(CultureInfo.InvariantCulture) + ": " + output.Description;

            StoredModelInspection existing = context.FindExisting(output);
            if (existing != null && existing.IsPresent)
            {
                context.Report(label, "already in the store as " + output.StoreName + "; skipped");
                continue;
            }

            context.Report(label, "writing " + output.StoreName);
            await step.RunAsync(context, output, cancellationToken).ConfigureAwait(false);
        }
    }
}
