using System;
using System.Threading;
using System.Threading.Tasks;

namespace SpeechModelTester.ModelManagement;

/// <summary>
/// Everything the application does about a model before it runs it, against one store folder: obtain the
/// original repositories, then do the one-time setup.
/// </summary>
public interface ISpeechModelWorkspace : IDisposable
{
    /// <summary>Gets the absolute path of the store folder.</summary>
    string StoreDirectory { get; }

    /// <summary>
    /// Makes sure every original repository the model needs is in the store at its pinned commit,
    /// downloading what is missing when that is allowed.
    /// </summary>
    /// <param name="model">The model.</param>
    /// <param name="allowDownload">Whether a repository that is not in the store may be downloaded.</param>
    /// <param name="progress">Where to report, or <see langword="null"/> for nowhere.</param>
    /// <param name="cancellationToken">A token that cancels the work.</param>
    /// <returns>The model, with the files of every repository.</returns>
    /// <exception cref="ModelManagementException">
    /// <see cref="ModelManagementFailure.ModelMissing"/> or <see cref="ModelManagementFailure.DownloadFailed"/>.
    /// </exception>
    /// <exception cref="OperationCanceledException">The work was cancelled.</exception>
    Task<AcquiredModel> AcquireAsync(
        SpeechModelDefinition model,
        bool allowDownload,
        IProgress<AcquireProgress> progress = null,
        CancellationToken cancellationToken = default);

    /// <summary>
    /// Makes sure the model's one-time setup has been done, doing it when it has not.
    /// </summary>
    /// <param name="acquired">The model, every original repository of it in the store.</param>
    /// <param name="progress">Where to report, or <see langword="null"/> for nowhere.</param>
    /// <param name="cancellationToken">A token that cancels the work.</param>
    /// <returns>The model's originals and its derived models, each with its files.</returns>
    /// <exception cref="ModelManagementException">
    /// <see cref="ModelManagementFailure.SetupNotImplemented"/> or <see cref="ModelManagementFailure.SetupFailed"/>.
    /// </exception>
    /// <exception cref="OperationCanceledException">The work was cancelled.</exception>
    Task<PreparedModel> PrepareAsync(
        AcquiredModel acquired,
        IProgress<SetupProgress> progress = null,
        CancellationToken cancellationToken = default);
}
