using System.Collections.Generic;
using System.Threading;
using System.Threading.Tasks;

namespace SpeechModelTester.ModelManagement;

/// <summary>
/// The one-time setup of one speech model: whatever has to be done to the publisher's original files,
/// once, before the runner can load them - converting a checkpoint to GGUF, exporting a codec to ONNX - with
/// every result kept in the store under a name of its own.
/// </summary>
/// <remarks>
/// <para>
/// A setup is IDEMPOTENT BY CONSTRUCTION: it says up front, in <see cref="PlanOutputs"/>, which derived
/// models it writes, and <see cref="ModelPreparer"/> runs it only when one of them is not in the store. A
/// setup therefore never has to check for its own earlier work. One that plans no outputs at all runs every
/// time, which is right for a setup that only checks something.
/// </para>
/// <para>
/// Most setups are a list of conversions and exports, each writing one derived model from one original
/// repository: <see cref="DerivedModelSetup"/> with <see cref="GgufConversionStep"/> and
/// <see cref="OnnxExportStep"/>. Maya1's is two steps - maya-research/maya1 converted to GGUF and the SNAC
/// decoder exported to ONNX - each passing its output's <see cref="DerivedModel.StoreName"/> as the output
/// name and <see cref="ModelSetupContext.CreateStoreProgress"/> as the progress sink. A model with no setup
/// written yet is a <see cref="PendingModelSetup"/> in <see cref="ModelSetupRegistry.CreateDefault"/>.
/// </para>
/// </remarks>
public interface IModelSetup
{
    /// <summary>Gets the name of the model this setup prepares, as the catalogue spells it.</summary>
    string ModelName { get; }

    /// <summary>
    /// Says which derived models the setup writes, in the order it writes them. Nothing is read or
    /// written: the names follow from the model's pinned repositories alone.
    /// </summary>
    /// <param name="model">The model.</param>
    /// <returns>The derived models; empty when the setup writes none.</returns>
    IReadOnlyList<DerivedModel> PlanOutputs(SpeechModelDefinition model);

    /// <summary>
    /// Does the one-time work, writing every planned output into the store.
    /// </summary>
    /// <param name="context">The model's files, the planned outputs, the store and a scratch folder.</param>
    /// <param name="cancellationToken">A token that cancels the work.</param>
    /// <returns>A task that completes when every planned output is in the store.</returns>
    /// <exception cref="ModelManagementException">
    /// <see cref="ModelManagementFailure.SetupNotImplemented"/> for a setup that has not been written yet.
    /// Any other exception is reported as <see cref="ModelManagementFailure.SetupFailed"/>.
    /// </exception>
    Task RunAsync(ModelSetupContext context, CancellationToken cancellationToken = default);
}
