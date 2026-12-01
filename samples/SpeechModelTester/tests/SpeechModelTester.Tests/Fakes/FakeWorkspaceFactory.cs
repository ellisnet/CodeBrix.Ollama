using System;
using System.Collections.Generic;
using System.Threading;
using System.Threading.Tasks;
using SpeechModelTester.ModelManagement;

namespace SpeechModelTester.Tests;

/// <summary>
/// Opens fake workspaces that "acquire" and "prepare" a model without touching any store, fail on request,
/// and move a manual clock so that phase timings are known.
/// </summary>
internal sealed class FakeWorkspaceFactory : ISpeechModelWorkspaceFactory
{
    private readonly ManualTimeProvider _time;

    /// <summary>
    /// Creates the factory.
    /// </summary>
    /// <param name="time">The clock each phase moves.</param>
    public FakeWorkspaceFactory(ManualTimeProvider time)
    {
        _time = time;
    }

    /// <summary>Gets every store folder a workspace was opened over.</summary>
    public List<string> OpenedStores { get; } = new List<string>();

    /// <summary>Gets the last workspace opened, or <see langword="null"/>.</summary>
    public FakeWorkspace LastWorkspace { get; private set; }

    /// <summary>Gets or sets what acquiring throws, or <see langword="null"/> to succeed.</summary>
    public Exception AcquireFailure { get; set; }

    /// <summary>Gets or sets what preparing throws, or <see langword="null"/> to succeed.</summary>
    public Exception PrepareFailure { get; set; }

    /// <summary>Gets or sets whether acquiring says it downloaded the model.</summary>
    public bool Downloads { get; set; }

    /// <summary>Gets or sets what the setup is to have done.</summary>
    public SetupOutcome SetupOutcome { get; set; } = SetupOutcome.AlreadyDone;

    /// <summary>Gets the derived models the setup is to have made, handed to the runner after the originals.</summary>
    public List<PreparedComponent> Derived { get; } = new List<PreparedComponent>();

    /// <summary>Gets or sets how long acquiring takes on the manual clock.</summary>
    public TimeSpan AcquireTime { get; set; } = TimeSpan.FromSeconds(1);

    /// <summary>Gets or sets how long preparing takes on the manual clock.</summary>
    public TimeSpan SetupTime { get; set; } = TimeSpan.FromSeconds(0.5);

    /// <inheritdoc />
    public ISpeechModelWorkspace Open(string storeDirectory)
    {
        OpenedStores.Add(storeDirectory);
        LastWorkspace = new FakeWorkspace(this, storeDirectory);
        return LastWorkspace;
    }

    /// <summary>A workspace over one folder.</summary>
    internal sealed class FakeWorkspace : ISpeechModelWorkspace
    {
        private readonly FakeWorkspaceFactory _factory;

        /// <summary>
        /// Creates the workspace.
        /// </summary>
        /// <param name="factory">The factory, whose settings it follows.</param>
        /// <param name="storeDirectory">The folder.</param>
        public FakeWorkspace(FakeWorkspaceFactory factory, string storeDirectory)
        {
            _factory = factory;
            StoreDirectory = storeDirectory;
        }

        /// <inheritdoc />
        public string StoreDirectory { get; }

        /// <summary>Gets the "allowDownload" the last acquire was given.</summary>
        public bool? AllowDownload { get; private set; }

        /// <summary>Gets whether the workspace was disposed.</summary>
        public bool Disposed { get; private set; }

        /// <inheritdoc />
        public Task<AcquiredModel> AcquireAsync(
            SpeechModelDefinition model,
            bool allowDownload,
            IProgress<AcquireProgress> progress = null,
            CancellationToken cancellationToken = default)
        {
            cancellationToken.ThrowIfCancellationRequested();
            AllowDownload = allowDownload;
            _factory._time.Advance(_factory.AcquireTime);
            if (_factory.AcquireFailure != null)
            {
                return Task.FromException<AcquiredModel>(_factory.AcquireFailure);
            }

            AcquiredModel acquired = FakeModels.Acquire(model, StoreDirectory, _factory.Downloads);
            foreach (AcquiredRepository repository in acquired.Repositories)
            {
                progress?.Report(AcquireProgress.AlreadyPresent(repository.Repository, repository.Inspection));
            }
            return Task.FromResult(acquired);
        }

        /// <inheritdoc />
        public Task<PreparedModel> PrepareAsync(
            AcquiredModel acquired,
            IProgress<SetupProgress> progress = null,
            CancellationToken cancellationToken = default)
        {
            cancellationToken.ThrowIfCancellationRequested();
            _factory._time.Advance(_factory.SetupTime);
            if (_factory.PrepareFailure != null)
            {
                return Task.FromException<PreparedModel>(_factory.PrepareFailure);
            }

            progress?.Report(new SetupProgress("setup for " + acquired.Model.Name, "already done", 0L, 0L));
            return Task.FromResult(FakeModels.Prepare(acquired, _factory.SetupOutcome, _factory.Derived));
        }

        /// <inheritdoc />
        public void Dispose()
        {
            Disposed = true;
        }
    }
}
