using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;

namespace SpeechModelTester.ModelManagement;

/// <summary>
/// Runs a model's one-time setup when, and only when, its work is not already in the store, and hands back
/// every file the runner needs.
/// </summary>
/// <remarks>
/// <para>
/// The setup says which derived models it writes; this looks each one up, and when every one of them is in
/// the store the setup does not run at all. That is what makes a second run of the same settings file cost
/// nothing here. A setup that plans no outputs runs every time.
/// </para>
/// <para>
/// While a setup runs, the process's temporary directory points at a scratch folder of the run's own inside
/// the store folder (see <see cref="ModelSetupContext.ScratchDirectory"/>), and the folder is deleted
/// afterwards however the setup ended.
/// </para>
/// </remarks>
public sealed class ModelPreparer
{
    /// <summary>The folder inside the store that scratch folders are made in.</summary>
    public const string ScratchFolderName = ".speechmodeltester-scratch";

    private readonly IBundleStore _store;
    private readonly ModelSetupRegistry _setups;

    /// <summary>
    /// Creates a preparer.
    /// </summary>
    /// <param name="store">The store; the caller keeps ownership of it.</param>
    /// <param name="setups">Which setup prepares which model.</param>
    /// <exception cref="ArgumentNullException">An argument is <see langword="null"/>.</exception>
    public ModelPreparer(IBundleStore store, ModelSetupRegistry setups)
    {
        ArgumentNullException.ThrowIfNull(store);
        ArgumentNullException.ThrowIfNull(setups);
        _store = store;
        _setups = setups;
    }

    /// <summary>
    /// Makes sure the model's one-time setup has been done, doing it when it has not.
    /// </summary>
    /// <param name="acquired">The model, every original repository of it in the store.</param>
    /// <param name="progress">
    /// Where to report, or <see langword="null"/> for nowhere. Reports are made on the thread the setup
    /// reports on, as things happen.
    /// </param>
    /// <param name="cancellationToken">A token that cancels the work.</param>
    /// <returns>The model's originals and its derived models, each with its files.</returns>
    /// <exception cref="ModelManagementException">
    /// <see cref="ModelManagementFailure.SetupNotImplemented"/> when the model has no setup yet;
    /// <see cref="ModelManagementFailure.SetupFailed"/> when the setup failed or did not write what it
    /// planned.
    /// </exception>
    /// <exception cref="OperationCanceledException">The work was cancelled.</exception>
    public async Task<PreparedModel> PrepareAsync(
        AcquiredModel acquired,
        IProgress<SetupProgress> progress = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(acquired);
        SpeechModelDefinition model = acquired.Model;

        IModelSetup setup = _setups.Find(model.Name)
            ?? throw new ModelManagementException(
                "setup for " + model.Name + " is not implemented yet",
                ModelManagementFailure.SetupNotImplemented);

        IReadOnlyList<DerivedModel> outputs = setup.PlanOutputs(model);
        IReadOnlyList<StoredModelInspection> before = await InspectOutputsAsync(outputs, cancellationToken)
            .ConfigureAwait(false);

        if (outputs.Count > 0 && AllPresent(before))
        {
            progress?.Report(new SetupProgress(
                "setup for " + model.Name,
                "already done: every derived model is in the store",
                0L,
                0L));
            return BuildPrepared(acquired, outputs, before, SetupOutcome.AlreadyDone);
        }

        progress?.Report(new SetupProgress("setup for " + model.Name, "starting", 0L, 0L));
        await RunSetupAsync(setup, acquired, outputs, before, progress, cancellationToken).ConfigureAwait(false);

        IReadOnlyList<StoredModelInspection> after = await InspectOutputsAsync(outputs, cancellationToken)
            .ConfigureAwait(false);
        for (int index = 0; index < outputs.Count; index++)
        {
            if (!after[index].IsPresent)
            {
                throw new ModelManagementException(
                    "setup for " + model.Name + " finished, but " + outputs[index].StoreName + " "
                        + after[index].Detail + ".",
                    ModelManagementFailure.SetupFailed);
            }
        }

        progress?.Report(new SetupProgress("setup for " + model.Name, "done", 0L, 0L));
        return BuildPrepared(acquired, outputs, after, SetupOutcome.Ran);
    }

    /// <summary>
    /// Runs a setup with the temporary directory pointed at a scratch folder on the store's volume, and
    /// removes the folder afterwards.
    /// </summary>
    /// <param name="setup">The setup.</param>
    /// <param name="acquired">The model.</param>
    /// <param name="outputs">The derived models it planned.</param>
    /// <param name="existing">What the store held under each output's name before the setup started.</param>
    /// <param name="progress">Where to report, or <see langword="null"/>.</param>
    /// <param name="cancellationToken">A token that cancels the work.</param>
    /// <returns>A task that completes when the setup has finished.</returns>
    /// <exception cref="ModelManagementException">The setup failed.</exception>
    private async Task RunSetupAsync(
        IModelSetup setup,
        AcquiredModel acquired,
        IReadOnlyList<DerivedModel> outputs,
        IReadOnlyList<StoredModelInspection> existing,
        IProgress<SetupProgress> progress,
        CancellationToken cancellationToken)
    {
        string scratchRoot = Path.Combine(_store.StoreDirectory, ScratchFolderName);
        string scratch = Path.Combine(scratchRoot, Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(scratch);
        try
        {
            var context = new ModelSetupContext(acquired, outputs, _store.Store, scratch, progress, existing);
            using (TemporaryDirectoryScope.RedirectTo(scratch))
            {
                await setup.RunAsync(context, cancellationToken).ConfigureAwait(false);
            }
        }
        catch (ModelManagementException)
        {
            throw;
        }
        catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
        {
            throw;
        }
        catch (Exception exception)
        {
            throw new ModelManagementException(
                "setup for " + acquired.Model.Name + " failed: " + exception.Message,
                ModelManagementFailure.SetupFailed,
                exception);
        }
        finally
        {
            DeleteScratch(scratch, scratchRoot);
        }
    }

    /// <summary>
    /// Looks every planned output up in the store.
    /// </summary>
    /// <param name="outputs">The planned outputs.</param>
    /// <param name="cancellationToken">A token that cancels the look.</param>
    /// <returns>One inspection per output, in the same order.</returns>
    private async Task<IReadOnlyList<StoredModelInspection>> InspectOutputsAsync(
        IReadOnlyList<DerivedModel> outputs,
        CancellationToken cancellationToken)
    {
        var inspections = new List<StoredModelInspection>(outputs.Count);
        foreach (DerivedModel output in outputs)
        {
            inspections.Add(await _store.InspectAsync(output.StoreName, null, cancellationToken).ConfigureAwait(false));
        }
        return inspections;
    }

    /// <summary>
    /// Whether every inspection found its model present.
    /// </summary>
    /// <param name="inspections">The inspections.</param>
    /// <returns><see langword="true"/> when every one did.</returns>
    private static bool AllPresent(IReadOnlyList<StoredModelInspection> inspections)
    {
        foreach (StoredModelInspection inspection in inspections)
        {
            if (!inspection.IsPresent)
            {
                return false;
            }
        }
        return true;
    }

    /// <summary>
    /// Puts the originals and the derived models together.
    /// </summary>
    /// <param name="acquired">The model.</param>
    /// <param name="outputs">The derived models.</param>
    /// <param name="inspections">What the store holds for each, all present.</param>
    /// <param name="outcome">What the setup did.</param>
    /// <returns>The prepared model.</returns>
    private static PreparedModel BuildPrepared(
        AcquiredModel acquired,
        IReadOnlyList<DerivedModel> outputs,
        IReadOnlyList<StoredModelInspection> inspections,
        SetupOutcome outcome)
    {
        var components = new List<PreparedComponent>(acquired.Repositories.Count + outputs.Count);
        foreach (AcquiredRepository repository in acquired.Repositories)
        {
            components.Add(PreparedComponent.FromRepository(repository));
        }
        for (int index = 0; index < outputs.Count; index++)
        {
            components.Add(PreparedComponent.FromDerived(outputs[index], inspections[index]));
        }

        return new PreparedModel(acquired, components, outcome);
    }

    /// <summary>
    /// Deletes a run's scratch folder, and the folder that holds the scratch folders when nothing else is in
    /// it. A folder that cannot be deleted is left for the next run's user to see; it is never a failure.
    /// </summary>
    /// <param name="scratch">The run's scratch folder.</param>
    /// <param name="scratchRoot">The folder that holds the scratch folders.</param>
    private static void DeleteScratch(string scratch, string scratchRoot)
    {
        try
        {
            if (Directory.Exists(scratch))
            {
                Directory.Delete(scratch, true);
            }
            if (Directory.Exists(scratchRoot) && !Directory.EnumerateFileSystemEntries(scratchRoot).Any())
            {
                Directory.Delete(scratchRoot, false);
            }
        }
        catch (IOException)
        {
            // Left where it is: a folder in use or already gone is not worth failing a run over.
        }
        catch (UnauthorizedAccessException)
        {
            // Left where it is, for the same reason.
        }
    }
}
