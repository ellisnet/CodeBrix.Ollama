using System;
using System.Threading;
using System.Threading.Tasks;

namespace SpeechModelTester.ModelManagement;

/// <summary>
/// The one implementation of <see cref="ISpeechModelWorkspace"/>: a <see cref="ModelAcquirer"/> and a
/// <see cref="ModelPreparer"/> over one store.
/// </summary>
public sealed class SpeechModelWorkspace : ISpeechModelWorkspace
{
    private readonly IBundleStore _store;
    private readonly ModelAcquirer _acquirer;
    private readonly ModelPreparer _preparer;
    private bool _disposed;

    /// <summary>
    /// Creates a workspace over a store, which it then owns and disposes.
    /// </summary>
    /// <param name="store">The store.</param>
    /// <param name="setups">Which setup prepares which model.</param>
    /// <exception cref="ArgumentNullException">An argument is <see langword="null"/>.</exception>
    public SpeechModelWorkspace(IBundleStore store, ModelSetupRegistry setups)
    {
        ArgumentNullException.ThrowIfNull(store);
        ArgumentNullException.ThrowIfNull(setups);

        _store = store;
        _acquirer = new ModelAcquirer(store);
        _preparer = new ModelPreparer(store, setups);
    }

    /// <inheritdoc />
    public string StoreDirectory
    {
        get { return _store.StoreDirectory; }
    }

    /// <inheritdoc />
    public Task<AcquiredModel> AcquireAsync(
        SpeechModelDefinition model,
        bool allowDownload,
        IProgress<AcquireProgress> progress = null,
        CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return _acquirer.AcquireAsync(model, allowDownload, progress, cancellationToken);
    }

    /// <inheritdoc />
    public Task<PreparedModel> PrepareAsync(
        AcquiredModel acquired,
        IProgress<SetupProgress> progress = null,
        CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return _preparer.PrepareAsync(acquired, progress, cancellationToken);
    }

    /// <summary>Disposes the store, which leaves every file where it is.</summary>
    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        _store.Dispose();
    }
}
