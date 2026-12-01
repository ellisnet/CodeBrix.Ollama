using System;
using System.Collections.Generic;
using System.Threading;
using System.Threading.Tasks;

namespace SpeechModelTester.ModelManagement;

/// <summary>
/// The setup of a model whose real setup has not been written yet. It says which derived models the real
/// one is expected to write, so that the plan is visible and testable now, and refuses to run.
/// </summary>
public sealed class PendingModelSetup : IModelSetup
{
    private static readonly IReadOnlyList<DerivedModel> NoOutputs = Array.Empty<DerivedModel>();

    private readonly Func<SpeechModelDefinition, IReadOnlyList<DerivedModel>> _plan;

    /// <summary>
    /// Creates a pending setup.
    /// </summary>
    /// <param name="modelName">The model it stands in for.</param>
    /// <param name="plan">
    /// The derived models the real setup is expected to write, or <see langword="null"/> when that is not
    /// known yet.
    /// </param>
    /// <exception cref="ArgumentException">The model name is blank.</exception>
    public PendingModelSetup(string modelName, Func<SpeechModelDefinition, IReadOnlyList<DerivedModel>> plan = null)
    {
        if (string.IsNullOrWhiteSpace(modelName))
        {
            throw new ArgumentException("A model name is required.", nameof(modelName));
        }

        ModelName = modelName;
        _plan = plan;
    }

    /// <inheritdoc />
    public string ModelName { get; }

    /// <inheritdoc />
    public IReadOnlyList<DerivedModel> PlanOutputs(SpeechModelDefinition model)
    {
        ArgumentNullException.ThrowIfNull(model);
        return _plan == null ? NoOutputs : _plan(model) ?? NoOutputs;
    }

    /// <inheritdoc />
    /// <returns>A task that always fails: the setup has not been written yet.</returns>
    public Task RunAsync(ModelSetupContext context, CancellationToken cancellationToken = default)
    {
        return Task.FromException(new ModelManagementException(
            "setup for " + ModelName + " is not implemented yet",
            ModelManagementFailure.SetupNotImplemented));
    }
}
