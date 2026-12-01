using System;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using System.Threading;
using System.Threading.Tasks;
using CodeBrix.Ollama.ModelManager;

namespace SpeechModelTester.ModelManagement.Tests;

/// <summary>
/// A store that exists only in memory, behind the <see cref="IBundleStore"/> seam: it says what it holds
/// when asked, lists a repository as two files, and "pulls" one by playing the store's own progress stream
/// and then holding it. Every call is counted, so a test can say that nothing was requested at all.
/// </summary>
internal sealed class FakeBundleStore : IBundleStore
{
    /// <summary>The size of the small file a fake pull plays.</summary>
    public const long ConfigBytes = 10L;

    /// <summary>The size of the large file a fake pull plays.</summary>
    public const long WeightsBytes = 100L;

    private readonly Dictionary<string, StoredModelInspection> _contents =
        new Dictionary<string, StoredModelInspection>(StringComparer.Ordinal);

    /// <summary>
    /// Creates an empty fake store.
    /// </summary>
    /// <param name="storeDirectory">The folder it claims to be in; a real one when a setup will run.</param>
    public FakeBundleStore(string storeDirectory)
    {
        StoreDirectory = storeDirectory;
    }

    /// <inheritdoc />
    public string StoreDirectory { get; }

    /// <inheritdoc />
    /// <remarks>Whatever the test set in <see cref="ModelStore"/>; <see langword="null"/> unless it set one.</remarks>
    public IModelStore Store
    {
        get { return ModelStore; }
    }

    /// <summary>
    /// Gets or sets the store a setup converts and exports with - a <see cref="RecordingModelStore"/> - or
    /// <see langword="null"/> for none.
    /// </summary>
    public IModelStore ModelStore { get; set; }

    /// <summary>Gets how many times a name was looked up.</summary>
    public int InspectCalls { get; private set; }

    /// <summary>Gets how many times the Hub was asked for a listing.</summary>
    public int ListCalls { get; private set; }

    /// <summary>Gets every repository a pull was started for, in order.</summary>
    public List<PinnedRepository> Pulled { get; } = new List<PinnedRepository>();

    /// <summary>Gets or sets what a listing throws, or <see langword="null"/> to answer.</summary>
    public Exception ListFailure { get; set; }

    /// <summary>Gets or sets what a pull throws after its first file, or <see langword="null"/> to finish.</summary>
    public Exception PullFailure { get; set; }

    /// <summary>Gets or sets whether a finished pull still leaves the repository missing.</summary>
    public bool PullLeavesItMissing { get; set; }

    /// <summary>Gets or sets the licence a listing states, or <see langword="null"/> for the pin's own.</summary>
    public string ListedLicenseId { get; set; }

    /// <summary>Gets whether the store has been disposed.</summary>
    public bool Disposed { get; private set; }

    /// <summary>
    /// Makes the store hold a pinned repository, complete and at its commit.
    /// </summary>
    /// <param name="repository">The repository.</param>
    public void AddPresent(PinnedRepository repository)
    {
        _contents[repository.StoreName] = Present(repository.StoreName, repository.Revision, repository.LicenseId);
    }

    /// <summary>
    /// Makes the store hold a derived model.
    /// </summary>
    /// <param name="storeName">Its name.</param>
    public void AddPresent(string storeName)
    {
        _contents[storeName] = Present(storeName, null, null);
    }

    /// <summary>
    /// Makes the store hold a derived GGUF model: a weights file and, for a model written as two files
    /// (Qwen3-TTS), its projectors.
    /// </summary>
    /// <param name="storeName">Its name.</param>
    /// <param name="modelPath">The weights file.</param>
    /// <param name="projectorPaths">The projector files, in manifest order.</param>
    public void AddPresentGguf(string storeName, string modelPath, params string[] projectorPaths)
    {
        _contents[storeName] = new StoredModelInspection(
            storeName,
            StoredModelState.Present,
            "is in the store",
            null,
            null,
            null,
            "gguf",
            modelPath,
            null,
            WeightsBytes,
            projectorPaths);
    }

    /// <summary>
    /// Makes the store hold a derived model that is there but broken: a file its manifest names is missing.
    /// </summary>
    /// <param name="storeName">Its name.</param>
    public void AddIncomplete(string storeName)
    {
        _contents[storeName] = new StoredModelInspection(
            storeName,
            StoredModelState.Incomplete,
            "is in the store but incomplete: the file snac_decoder.onnx is missing",
            null,
            null,
            null,
            "onnx",
            null,
            null,
            0L);
    }

    /// <summary>
    /// Makes the store answer a name with a given inspection.
    /// </summary>
    /// <param name="inspection">The inspection.</param>
    public void Set(StoredModelInspection inspection)
    {
        _contents[inspection.StoreName] = inspection;
    }

    /// <inheritdoc />
    public Task<StoredModelInspection> InspectAsync(
        string storeName,
        string expectedRevision,
        CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        InspectCalls++;
        return Task.FromResult(_contents.TryGetValue(storeName, out StoredModelInspection inspection)
            ? inspection
            : StoredModelInspection.Missing(storeName));
    }

    /// <inheritdoc />
    public Task<RepositoryListing> ListAsync(PinnedRepository repository, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        ListCalls++;
        if (ListFailure != null)
        {
            return Task.FromException<RepositoryListing>(ListFailure);
        }

        return Task.FromResult(new RepositoryListing(
            repository,
            repository.Revision,
            2,
            ConfigBytes + WeightsBytes,
            ListedLicenseId ?? repository.LicenseId,
            repository.PageUrl));
    }

    /// <inheritdoc />
    public async IAsyncEnumerable<PullProgress> PullAsync(
        PinnedRepository repository,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        Pulled.Add(repository);
        await Task.Yield();

        yield return new PullProgress("listing " + repository.Repository);
        yield return new PullProgress("pulling config.json", null, ConfigBytes, 0L);
        yield return new PullProgress("pulling config.json", "sha256:" + new string('a', 64), ConfigBytes, ConfigBytes);
        cancellationToken.ThrowIfCancellationRequested();

        if (PullFailure != null)
        {
            throw PullFailure;
        }

        yield return new PullProgress("pulling model.safetensors", "sha256:" + new string('b', 64), WeightsBytes, 0L);
        yield return new PullProgress("pulling model.safetensors", "sha256:" + new string('b', 64), WeightsBytes, 40L);
        yield return new PullProgress("pulling model.safetensors", "sha256:" + new string('b', 64), WeightsBytes, WeightsBytes);
        cancellationToken.ThrowIfCancellationRequested();
        yield return new PullProgress("checking stored files");
        yield return new PullProgress("writing manifest");
        yield return new PullProgress("success");

        if (!PullLeavesItMissing)
        {
            AddPresent(repository);
        }
    }

    /// <inheritdoc />
    public void Dispose()
    {
        Disposed = true;
    }

    /// <summary>
    /// An inspection of a model that is present, with two files.
    /// </summary>
    /// <param name="storeName">The name.</param>
    /// <param name="revision">The commit recorded, or <see langword="null"/>.</param>
    /// <param name="licenseId">The licence recorded, or <see langword="null"/>.</param>
    /// <returns>The inspection.</returns>
    private StoredModelInspection Present(string storeName, string revision, string licenseId)
    {
        var files = new[]
        {
            new StoredFile("config.json", "/fake/blobs/sha256-" + new string('a', 64), ConfigBytes),
            new StoredFile("model.safetensors", "/fake/blobs/sha256-" + new string('b', 64), WeightsBytes)
        };

        return new StoredModelInspection(
            storeName,
            StoredModelState.Present,
            "is in the store",
            revision,
            licenseId,
            licenseId == null ? null : "https://huggingface.co/x",
            "pytorch",
            null,
            files,
            ConfigBytes + WeightsBytes);
    }
}
