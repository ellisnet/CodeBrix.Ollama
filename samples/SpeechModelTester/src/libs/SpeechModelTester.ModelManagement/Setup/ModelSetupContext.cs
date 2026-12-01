using System;
using System.Collections.Generic;
using CodeBrix.Ollama.ModelManager;

namespace SpeechModelTester.ModelManagement;

/// <summary>
/// Everything one run of a model's one-time setup works with: the model's original files, the derived
/// models it is to write, the store to write them into, a scratch folder on the store's own volume, and
/// where to report.
/// </summary>
public sealed class ModelSetupContext
{
    private readonly IProgress<SetupProgress> _progress;
    private readonly IReadOnlyList<StoredModelInspection> _existing;

    /// <summary>
    /// Assembles a context.
    /// </summary>
    /// <param name="acquired">The model, every original repository of it in the store.</param>
    /// <param name="outputs">The derived models the setup planned, in the order it writes them.</param>
    /// <param name="store">The store to convert and export with; a fake may pass <see langword="null"/>.</param>
    /// <param name="scratchDirectory">A folder of this run's own on the store's volume, already created.</param>
    /// <param name="progress">Where to report, or <see langword="null"/> for nowhere.</param>
    /// <param name="existing">
    /// What the store held under each output's name before the setup started, in the order of
    /// <paramref name="outputs"/>, or <see langword="null"/> when that is not known.
    /// </param>
    /// <exception cref="ArgumentNullException">The model, the outputs or the folder is <see langword="null"/>.</exception>
    /// <exception cref="ArgumentException">There is not one inspection per output.</exception>
    public ModelSetupContext(
        AcquiredModel acquired,
        IReadOnlyList<DerivedModel> outputs,
        IModelStore store,
        string scratchDirectory,
        IProgress<SetupProgress> progress,
        IReadOnlyList<StoredModelInspection> existing = null)
    {
        ArgumentNullException.ThrowIfNull(acquired);
        ArgumentNullException.ThrowIfNull(outputs);
        ArgumentNullException.ThrowIfNull(scratchDirectory);
        if (existing != null && existing.Count != outputs.Count)
        {
            throw new ArgumentException(
                "There are " + outputs.Count + " outputs and " + existing.Count + " inspections of them.",
                nameof(existing));
        }

        Acquired = acquired;
        Outputs = outputs;
        Store = store;
        ScratchDirectory = scratchDirectory;
        _progress = progress;
        _existing = existing;
    }

    /// <summary>Gets the model, every original repository of it in the store.</summary>
    public AcquiredModel Acquired { get; }

    /// <summary>Gets the derived models the setup planned, in the order it writes them.</summary>
    public IReadOnlyList<DerivedModel> Outputs { get; }

    /// <summary>
    /// Gets the store to convert and export with - <see cref="IModelStore.ConvertToGgufAsync"/>,
    /// <see cref="IModelStore.ExportToOnnxAsync"/> and the rest - or <see langword="null"/> in a test that
    /// supplies none.
    /// </summary>
    public IModelStore Store { get; }

    /// <summary>
    /// Gets a folder of this run's own, created inside the store folder and so on the store's volume, and
    /// deleted when the setup ends. While the setup runs, the process's temporary directory (TMPDIR, or TMP
    /// and TEMP on Windows) points here too, because the store's conversions lay a checkpoint out under the
    /// temporary directory first - and a checkpoint is gigabytes that must not land on the boot drive.
    /// </summary>
    public string ScratchDirectory { get; }

    /// <summary>
    /// Finds the derived model that plays a role.
    /// </summary>
    /// <param name="role">One of the <see cref="ComponentRoles"/> values.</param>
    /// <returns>The derived model, or <see langword="null"/> when none was planned in that role.</returns>
    public DerivedModel FindOutput(string role)
    {
        foreach (DerivedModel output in Outputs)
        {
            if (string.Equals(output.Role, role, StringComparison.Ordinal))
            {
                return output;
            }
        }

        return null;
    }

    /// <summary>
    /// What the store held under an output's name before the setup started: the setup runs when ONE output
    /// is missing, and a setup of several steps skips the steps whose output is already there.
    /// </summary>
    /// <param name="output">One of <see cref="Outputs"/>.</param>
    /// <returns>The inspection, or <see langword="null"/> when it is not known or the output is not one of these.</returns>
    public StoredModelInspection FindExisting(DerivedModel output)
    {
        if (output == null || _existing == null)
        {
            return null;
        }

        for (int index = 0; index < Outputs.Count; index++)
        {
            if (string.Equals(Outputs[index].StoreName, output.StoreName, StringComparison.OrdinalIgnoreCase))
            {
                return _existing[index];
            }
        }

        return null;
    }

    /// <summary>
    /// Reports what the setup is doing.
    /// </summary>
    /// <param name="step">The step, for example "converting maya1 to GGUF".</param>
    /// <param name="status">What the step is doing, or <see langword="null"/>.</param>
    public void Report(string step, string status = null)
    {
        _progress?.Report(new SetupProgress(step, status, 0L, 0L));
    }

    /// <summary>
    /// A progress sink to hand the store's conversions and exports, which forwards each of the store's
    /// reports as a report of one step. It reports on the thread the store reports on, at once.
    /// </summary>
    /// <param name="step">The step the store's reports belong to.</param>
    /// <returns>The sink.</returns>
    public IProgress<PullProgress> CreateStoreProgress(string step)
    {
        if (string.IsNullOrWhiteSpace(step))
        {
            throw new ArgumentException("A step is required.", nameof(step));
        }

        return new StoreProgressForwarder(step, _progress);
    }

    /// <summary>Forwards the store's reports as reports of one setup step.</summary>
    private sealed class StoreProgressForwarder : IProgress<PullProgress>
    {
        private readonly string _step;
        private readonly IProgress<SetupProgress> _progress;

        /// <summary>
        /// Creates the forwarder.
        /// </summary>
        /// <param name="step">The step the reports belong to.</param>
        /// <param name="progress">Where to forward them, or <see langword="null"/>.</param>
        public StoreProgressForwarder(string step, IProgress<SetupProgress> progress)
        {
            _step = step;
            _progress = progress;
        }

        /// <inheritdoc />
        public void Report(PullProgress value)
        {
            if (value == null)
            {
                return;
            }

            _progress?.Report(new SetupProgress(_step, value.Status, value.CompletedBytes, value.TotalBytes));
        }
    }
}
