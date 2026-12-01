using System;
using System.Threading;
using System.Threading.Tasks;

namespace SpeechModelTester.ModelRunning;

/// <summary>
/// The loader of a model whose runner has not been written yet. It refuses to load.
/// </summary>
public sealed class PendingSpeechSynthesizerLoader : ISpeechSynthesizerLoader
{
    /// <summary>
    /// Creates a pending loader.
    /// </summary>
    /// <param name="modelName">The model it stands in for.</param>
    /// <param name="reason">
    /// Why, and what is already in place, as a clause that follows "is not implemented yet: ", or
    /// <see langword="null"/> to say nothing more.
    /// </param>
    /// <exception cref="ArgumentException">The model name is blank.</exception>
    public PendingSpeechSynthesizerLoader(string modelName, string reason = null)
    {
        if (string.IsNullOrWhiteSpace(modelName))
        {
            throw new ArgumentException("A model name is required.", nameof(modelName));
        }

        ModelName = modelName;
        Reason = string.IsNullOrWhiteSpace(reason) ? null : reason.Trim();
    }

    /// <inheritdoc />
    public string ModelName { get; }

    /// <summary>Gets why the runner is not written yet, or <see langword="null"/>.</summary>
    public string Reason { get; }

    /// <inheritdoc />
    /// <returns>A task that always fails: the runner has not been written yet.</returns>
    public Task<ISpeechSynthesizer> LoadAsync(SpeechModelFiles files, CancellationToken cancellationToken = default)
    {
        return Task.FromException<ISpeechSynthesizer>(new SpeechRunningException(
            "speech generation for " + ModelName + " is not implemented yet" + (Reason == null ? string.Empty : ": " + Reason),
            SpeechRunningFailure.NotImplemented));
    }
}
