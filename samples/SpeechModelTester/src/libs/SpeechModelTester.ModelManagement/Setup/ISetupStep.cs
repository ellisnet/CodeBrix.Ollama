using System.Threading;
using System.Threading.Tasks;

namespace SpeechModelTester.ModelManagement;

/// <summary>
/// One step of a one-time setup: it writes ONE derived model into the store from ONE of the model's original
/// repositories - a GGUF conversion (<see cref="GgufConversionStep"/>) or an ONNX export
/// (<see cref="OnnxExportStep"/>). <see cref="DerivedModelSetup"/> runs a model's steps in order.
/// </summary>
public interface ISetupStep
{
    /// <summary>Gets the role of the original repository the step reads; one of the <see cref="ComponentRoles"/> values.</summary>
    string SourceRole { get; }

    /// <summary>Gets the role of the derived model the step writes; one of the <see cref="ComponentRoles"/> values.</summary>
    string OutputRole { get; }

    /// <summary>
    /// Names the derived model the step writes. Nothing is read or written: the name follows from the
    /// model's pinned repositories alone.
    /// </summary>
    /// <param name="model">The model.</param>
    /// <returns>The derived model.</returns>
    /// <exception cref="System.ArgumentException">The model has no repository in <see cref="SourceRole"/>.</exception>
    DerivedModel Plan(SpeechModelDefinition model);

    /// <summary>
    /// Writes the derived model into the store under <paramref name="output"/>'s name.
    /// </summary>
    /// <param name="context">The model's files, the store and where to report.</param>
    /// <param name="output">The derived model to write, as <see cref="Plan"/> named it.</param>
    /// <param name="cancellationToken">A token that cancels the work.</param>
    /// <returns>A task that completes when the derived model is in the store.</returns>
    Task RunAsync(ModelSetupContext context, DerivedModel output, CancellationToken cancellationToken = default);
}
