using System;
using System.Threading;
using System.Threading.Tasks;

namespace SpeechModelTester.ModelRunning;

/// <summary>
/// Loads one speech model from its resolved files. Loading is a step of its own, apart from generating,
/// because it is often the larger part of the time a run takes and the application reports the two
/// separately.
/// </summary>
/// <remarks>
/// A model that CodeBrix.Ollama.ModelRunner runs through its ISpeechModel contract needs no loader class of
/// its own: <see cref="SpeechModelLoader"/> is the loader, and the model supplies only a factory that turns
/// its <see cref="SpeechModelFiles"/> into a loaded ISpeechModel - Maya1's is
/// <see cref="Maya1SynthesizerFactory.LoadAsync"/>. Registering it in
/// <see cref="SpeechSynthesizerRegistry.CreateDefault"/> in place of the pending one is the whole of the
/// change.
/// </remarks>
public interface ISpeechSynthesizerLoader
{
    /// <summary>Gets the name of the model this loader loads.</summary>
    string ModelName { get; }

    /// <summary>
    /// Loads the model.
    /// </summary>
    /// <param name="files">Every file of the model, by part.</param>
    /// <param name="cancellationToken">A token that cancels the load.</param>
    /// <returns>The loaded model; the caller disposes it.</returns>
    /// <exception cref="SpeechRunningException">
    /// <see cref="SpeechRunningFailure.NotImplemented"/> for a model with no runner yet;
    /// <see cref="SpeechRunningFailure.MissingFiles"/> when a part it needs is not among the files;
    /// <see cref="SpeechRunningFailure.LoadFailed"/> when loading failed.
    /// </exception>
    /// <exception cref="OperationCanceledException">The load was cancelled.</exception>
    Task<ISpeechSynthesizer> LoadAsync(SpeechModelFiles files, CancellationToken cancellationToken = default);

    /// <summary>
    /// Checks, before anything is downloaded, converted or loaded, that the model can take a request - its
    /// generation overrides above all - so that a misspelt override costs a second rather than a download.
    /// The default checks nothing; the synthesizer still checks everything when it generates.
    /// </summary>
    /// <param name="request">The request the run will make.</param>
    /// <exception cref="SpeechRunningException">
    /// <see cref="SpeechRunningFailure.InvalidSetting"/>: an override the model does not take, or a value it
    /// cannot use.
    /// </exception>
    void CheckRequest(SpeechRequest request)
    {
    }
}
