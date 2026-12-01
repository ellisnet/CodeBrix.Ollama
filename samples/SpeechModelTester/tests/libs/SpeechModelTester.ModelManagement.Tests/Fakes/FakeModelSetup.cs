using System;
using System.Collections.Generic;
using System.IO;
using System.Threading;
using System.Threading.Tasks;

namespace SpeechModelTester.ModelManagement.Tests;

/// <summary>
/// A setup whose plan and whose work a test decides, and which records what it saw while it ran.
/// </summary>
internal sealed class FakeModelSetup : IModelSetup
{
    private readonly IReadOnlyList<DerivedModel> _outputs;
    private readonly Func<ModelSetupContext, Task> _work;

    /// <summary>
    /// Creates the setup.
    /// </summary>
    /// <param name="modelName">The model it prepares.</param>
    /// <param name="outputs">What it plans to write.</param>
    /// <param name="work">What a run does, or <see langword="null"/> to do nothing.</param>
    public FakeModelSetup(string modelName, IReadOnlyList<DerivedModel> outputs, Func<ModelSetupContext, Task> work)
    {
        ModelName = modelName;
        _outputs = outputs ?? Array.Empty<DerivedModel>();
        _work = work;
    }

    /// <inheritdoc />
    public string ModelName { get; }

    /// <summary>Gets how many times the setup ran.</summary>
    public int Runs { get; private set; }

    /// <summary>Gets the context of the last run, or <see langword="null"/>.</summary>
    public ModelSetupContext LastContext { get; private set; }

    /// <summary>Gets the temporary directory .NET reported while the last run was going on.</summary>
    public string TempPathDuringRun { get; private set; }

    /// <summary>Gets whether the scratch folder existed while the last run was going on.</summary>
    public bool ScratchExistedDuringRun { get; private set; }

    /// <inheritdoc />
    public IReadOnlyList<DerivedModel> PlanOutputs(SpeechModelDefinition model)
    {
        return _outputs;
    }

    /// <inheritdoc />
    public async Task RunAsync(ModelSetupContext context, CancellationToken cancellationToken = default)
    {
        Runs++;
        LastContext = context;
        TempPathDuringRun = Path.GetTempPath();
        ScratchExistedDuringRun = Directory.Exists(context.ScratchDirectory);
        if (_work != null)
        {
            await _work(context).ConfigureAwait(false);
        }
    }
}
