using System;
using System.Threading;
using System.Threading.Tasks;

namespace SpeechModelTester.ModelRunning;

/// <summary>
/// A speech model loaded and ready: it turns a request into audio, as many times as it is asked, until it
/// is disposed.
/// </summary>
public interface ISpeechSynthesizer : IDisposable
{
    /// <summary>Gets the name of the model that is loaded.</summary>
    string ModelName { get; }

    /// <summary>
    /// Generates speech.
    /// </summary>
    /// <param name="request">What to say, in which voice, with which seed and overrides.</param>
    /// <param name="cancellationToken">A token that cancels the generation.</param>
    /// <returns>The audio as floating-point samples, with the sample rate and the statistics.</returns>
    /// <exception cref="SpeechRunningException">
    /// <see cref="SpeechRunningFailure.InvalidSetting"/> for an override the model does not take or a value
    /// out of range; <see cref="SpeechRunningFailure.GenerationFailed"/> when generating failed.
    /// </exception>
    /// <exception cref="OperationCanceledException">The generation was cancelled.</exception>
    /// <exception cref="ObjectDisposedException">The synthesizer has been disposed.</exception>
    Task<SpeechResult> SynthesizeAsync(SpeechRequest request, CancellationToken cancellationToken = default);
}
