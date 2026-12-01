using System;
using System.Collections.Generic;

namespace SpeechModelTester.ModelManagement;

/// <summary>
/// The one exception this library raises for a failure of its own or of the store underneath it. Catch
/// this and nothing else.
/// </summary>
/// <remarks>
/// Cancellation is NOT wrapped: an <see cref="OperationCanceledException"/> travels out exactly as it was
/// raised, because an application handles it by what it is rather than by what it happened during.
/// </remarks>
public sealed class ModelManagementException : Exception
{
    private static readonly IReadOnlyList<PinnedRepository> NoRepositories = Array.Empty<PinnedRepository>();

    /// <summary>
    /// Raises a failure with a message.
    /// </summary>
    /// <param name="message">What went wrong, in a sentence fit to show a person.</param>
    /// <param name="failure">Which kind of failure it is.</param>
    public ModelManagementException(string message, ModelManagementFailure failure)
        : this(message, failure, null, null)
    {
    }

    /// <summary>
    /// Raises a failure with a message and the exception that caused it.
    /// </summary>
    /// <param name="message">What went wrong, in a sentence fit to show a person.</param>
    /// <param name="failure">Which kind of failure it is.</param>
    /// <param name="innerException">The exception this one was translated from.</param>
    public ModelManagementException(string message, ModelManagementFailure failure, Exception innerException)
        : this(message, failure, null, innerException)
    {
    }

    /// <summary>
    /// Raises a failure with a message, the repositories it concerns and the exception that caused it.
    /// </summary>
    /// <param name="message">What went wrong, in a sentence fit to show a person.</param>
    /// <param name="failure">Which kind of failure it is.</param>
    /// <param name="repositories">
    /// The repositories the failure concerns - for <see cref="ModelManagementFailure.ModelMissing"/>, every
    /// one that is not in the store - or <see langword="null"/> for none.
    /// </param>
    /// <param name="innerException">The exception this one was translated from.</param>
    public ModelManagementException(
        string message,
        ModelManagementFailure failure,
        IReadOnlyList<PinnedRepository> repositories,
        Exception innerException)
        : base(message, innerException)
    {
        Failure = failure;
        Repositories = repositories ?? NoRepositories;
    }

    /// <summary>Gets which kind of failure this is.</summary>
    public ModelManagementFailure Failure { get; }

    /// <summary>
    /// Gets the repositories the failure concerns: for <see cref="ModelManagementFailure.ModelMissing"/>,
    /// every one that is not in the store. Never <see langword="null"/>.
    /// </summary>
    public IReadOnlyList<PinnedRepository> Repositories { get; }
}
