using System;

namespace SpeechModelTester.ModelRunning;

/// <summary>
/// The one exception this library raises: loading, generating or writing failed, or a value cannot be used.
/// Every exception the model runner raises is translated into this one, with the original kept as the inner
/// exception, so nothing above has to know the runner's own hierarchy.
/// </summary>
/// <remarks>
/// Cancellation is NOT wrapped: an <see cref="OperationCanceledException"/> travels out exactly as it was
/// raised.
/// </remarks>
public sealed class SpeechRunningException : Exception
{
    /// <summary>
    /// Raises a failure with a message.
    /// </summary>
    /// <param name="message">What went wrong, in a sentence fit to show a person.</param>
    /// <param name="failure">Which kind of failure it is.</param>
    public SpeechRunningException(string message, SpeechRunningFailure failure)
        : this(message, failure, null)
    {
    }

    /// <summary>
    /// Raises a failure with a message and the exception that caused it.
    /// </summary>
    /// <param name="message">What went wrong, in a sentence fit to show a person.</param>
    /// <param name="failure">Which kind of failure it is.</param>
    /// <param name="innerException">The exception this one was translated from, or <see langword="null"/>.</param>
    public SpeechRunningException(string message, SpeechRunningFailure failure, Exception innerException)
        : base(message, innerException)
    {
        Failure = failure;
    }

    /// <summary>Gets which kind of failure this is.</summary>
    public SpeechRunningFailure Failure { get; }
}
