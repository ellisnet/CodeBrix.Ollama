using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Net.Http;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using CodeBrix.Ollama.ModelManager;

namespace SpeechModelTester.ModelManagement;

/// <summary>
/// The one implementation of <see cref="IBundleStore"/>: a CodeBrix.Ollama.ModelManager store in a folder
/// the settings file names, filled from the Hugging Face Hub with the store's own bundle pull.
/// </summary>
/// <remarks>
/// <para>
/// One store is meant to be created for a run and disposed at its end: the download client and its pooled
/// connections are built on the first request and released on disposal. Every file stays where it is.
/// </para>
/// <para>
/// Looking a name up never writes anything, so a run that is not allowed to download leaves a store
/// folder that did not exist exactly as it found it - not there.
/// </para>
/// </remarks>
public sealed class ModelStoreBundleStore : IBundleStore
{
    /// <summary>How a digest is spelled inside a manifest.</summary>
    private const string DigestPrefix = "sha256:";

    /// <summary>How many hexadecimal characters follow the prefix.</summary>
    private const int Sha256HexLength = 64;

    /// <summary>The folder inside the store the blobs live in.</summary>
    private const string BlobsFolderName = "blobs";

    private static readonly IReadOnlyList<StoredFile> NoFiles = Array.Empty<StoredFile>();

    private readonly ModelStoreOptions _options;
    private readonly ModelStore _store;
    private bool _disposed;

    /// <summary>
    /// Opens the store in a folder, which need not exist: it is created by the first pull, not before.
    /// </summary>
    /// <param name="storeDirectory">The store folder.</param>
    /// <exception cref="ArgumentException">The folder is blank.</exception>
    public ModelStoreBundleStore(string storeDirectory)
        : this(storeDirectory, null)
    {
    }

    /// <summary>
    /// Opens the store with every request going through a message handler of the caller's, which is how
    /// the offline tests reach a Hub that exists only in memory.
    /// </summary>
    /// <param name="storeDirectory">The store folder.</param>
    /// <param name="messageHandler">
    /// The handler every request goes through, or <see langword="null"/> for the ordinary one. A handler
    /// supplied here is NOT disposed with the store, because the caller who made it owns it.
    /// </param>
    /// <exception cref="ArgumentException">The folder is blank.</exception>
    internal ModelStoreBundleStore(string storeDirectory, HttpMessageHandler messageHandler)
    {
        if (string.IsNullOrWhiteSpace(storeDirectory))
        {
            throw new ArgumentException("A store folder is required.", nameof(storeDirectory));
        }

        _options = new ModelStoreOptions
        {
            StoreDirectory = Path.GetFullPath(storeDirectory),
            HttpMessageHandler = messageHandler
        };
        _store = new ModelStore(_options);
        StoreDirectory = _store.StoreDirectory;
    }

    /// <inheritdoc />
    public string StoreDirectory { get; }

    /// <inheritdoc />
    public IModelStore Store
    {
        get
        {
            ThrowIfDisposed();
            return _store;
        }
    }

    /// <inheritdoc />
    public async Task<StoredModelInspection> InspectAsync(
        string storeName,
        string expectedRevision,
        CancellationToken cancellationToken = default)
    {
        ThrowIfDisposed();
        if (string.IsNullOrWhiteSpace(storeName))
        {
            throw new ArgumentException("A store name is required.", nameof(storeName));
        }

        if (!Directory.Exists(StoreDirectory))
        {
            return StoredModelInspection.Missing(
                storeName, "is not in the store (the store folder " + StoreDirectory + " does not exist yet)");
        }

        if (!await _store.ExistsAsync(storeName, cancellationToken).ConfigureAwait(false))
        {
            return StoredModelInspection.Missing(storeName);
        }

        ModelInfo info;
        ResolvedModel resolved;
        try
        {
            info = await _store.ShowAsync(storeName, cancellationToken).ConfigureAwait(false);
            resolved = await _store.ResolveAsync(storeName, cancellationToken).ConfigureAwait(false);
        }
        catch (ModelNotFoundException)
        {
            return StoredModelInspection.Missing(storeName);
        }
        catch (Exception exception) when (IsStoreReadFailure(exception))
        {
            return Describe(
                storeName,
                StoredModelState.Incomplete,
                "is in the store but could not be read (" + exception.Message + ")",
                null,
                null,
                null,
                0L);
        }

        string recordedRevision = ReadRevision(info.Config);
        long totalBytes = info.Manifest?.GetTotalSize() ?? 0L;

        if (expectedRevision != null
            && !string.Equals(recordedRevision, expectedRevision, StringComparison.OrdinalIgnoreCase))
        {
            string detail = recordedRevision == null
                ? "is in the store, but its record names no commit, so it was not pulled at commit "
                    + expectedRevision + " (it may have been imported from a folder)"
                : "is in the store, but its record names commit " + recordedRevision + " rather than "
                    + expectedRevision;
            return Describe(storeName, StoredModelState.WrongRevision, detail, recordedRevision, info, resolved, totalBytes);
        }

        string trouble = FindMissingOrWrongSizedBlob(info.Manifest);
        if (trouble != null)
        {
            return Describe(
                storeName,
                StoredModelState.Incomplete,
                "is in the store but incomplete: " + trouble,
                recordedRevision,
                info,
                resolved,
                totalBytes);
        }

        return Describe(
            storeName,
            StoredModelState.Present,
            "is in the store",
            recordedRevision,
            info,
            resolved,
            totalBytes);
    }

    /// <inheritdoc />
    public async Task<RepositoryListing> ListAsync(
        PinnedRepository repository,
        CancellationToken cancellationToken = default)
    {
        ThrowIfDisposed();
        ArgumentNullException.ThrowIfNull(repository);

        BundleDefinition definition = repository.ToBundleDefinition();
        using var source = new HuggingFaceHubSource(
            definition.Repository, definition.Revision, definition.Filter, _options);
        BundleListing listing = await source.ListAsync(cancellationToken).ConfigureAwait(false);

        return new RepositoryListing(
            repository,
            listing.ResolvedRevision,
            listing.Files.Count,
            listing.TotalBytes,
            listing.LicenseId,
            listing.LicenseSource);
    }

    /// <inheritdoc />
    public IAsyncEnumerable<PullProgress> PullAsync(
        PinnedRepository repository,
        CancellationToken cancellationToken = default)
    {
        ThrowIfDisposed();
        ArgumentNullException.ThrowIfNull(repository);

        // A bundle pull is always ASKED FOR: the plain PullAsync(name) means the registry protocol, which
        // cannot serve a repository of checkpoint files. The definition carries the pinned commit as the
        // revision, so the listing is of that commit and nothing else.
        BundleDefinition definition = repository.ToBundleDefinition();
        return _store.PullAsync(definition.Name, definition.ToPullOptions(), cancellationToken);
    }

    /// <summary>
    /// Releases the download client and its pooled connections, and leaves every file exactly where it is.
    /// </summary>
    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        _store.Dispose();
    }

    /// <summary>
    /// Builds an inspection from what the store reported.
    /// </summary>
    /// <param name="storeName">The name that was looked up.</param>
    /// <param name="state">What was found.</param>
    /// <param name="detail">A phrase that says what was found.</param>
    /// <param name="recordedRevision">The commit the record names, or <see langword="null"/>.</param>
    /// <param name="info">What the store showed, or <see langword="null"/>.</param>
    /// <param name="resolved">What the store resolved, or <see langword="null"/>.</param>
    /// <param name="totalBytes">Every byte the manifest names.</param>
    /// <returns>The inspection.</returns>
    private static StoredModelInspection Describe(
        string storeName,
        StoredModelState state,
        string detail,
        string recordedRevision,
        ModelInfo info,
        ResolvedModel resolved,
        long totalBytes)
    {
        return new StoredModelInspection(
            storeName,
            state,
            detail,
            recordedRevision,
            info?.License?.LicenseId,
            info?.License?.LicenseSource,
            resolved?.Format ?? info?.Format,
            resolved?.ModelPath,
            ToStoredFiles(resolved),
            totalBytes,
            resolved?.ProjectorPaths);
    }

    /// <summary>
    /// The files of a resolved bundle, in manifest order.
    /// </summary>
    /// <param name="resolved">What the store resolved, which may be <see langword="null"/>.</param>
    /// <returns>The files; empty for a GGUF model or when nothing was resolved.</returns>
    private static IReadOnlyList<StoredFile> ToStoredFiles(ResolvedModel resolved)
    {
        if (resolved?.Files == null || resolved.Files.Count == 0)
        {
            return NoFiles;
        }

        var files = new List<StoredFile>(resolved.Files.Count);
        foreach (ResolvedFile file in resolved.Files)
        {
            files.Add(new StoredFile(file.Name, file.BlobPath, file.Size));
        }
        return files.AsReadOnly();
    }

    /// <summary>
    /// The commit a model's config records, which a Hugging Face pull writes and an import does not.
    /// </summary>
    /// <param name="config">The config, which may be <see langword="null"/>.</param>
    /// <returns>The commit, or <see langword="null"/> when none is recorded.</returns>
    private static string ReadRevision(ModelConfig config)
    {
        if (config?.AdditionalProperties == null
            || !config.AdditionalProperties.TryGetValue(ModelConfigKeys.Revision, out JsonElement value)
            || value.ValueKind != JsonValueKind.String)
        {
            return null;
        }

        string revision = value.GetString();
        return string.IsNullOrWhiteSpace(revision) ? null : revision;
    }

    /// <summary>
    /// Names the first file a manifest names that is not on disk at the size the manifest states. Nothing is
    /// hashed: a complete check would read every byte of a model several gigabytes large on every run.
    /// </summary>
    /// <param name="manifest">The manifest to check, which may be <see langword="null"/>.</param>
    /// <returns>A phrase naming the trouble, or <see langword="null"/> when every file is there.</returns>
    private string FindMissingOrWrongSizedBlob(ModelManifest manifest)
    {
        if (manifest == null)
        {
            return "it has no manifest";
        }

        var layers = new List<ModelLayer>();
        if (manifest.Layers != null)
        {
            layers.AddRange(manifest.Layers);
        }
        if (manifest.Config != null)
        {
            layers.Add(manifest.Config);
        }

        foreach (ModelLayer layer in layers)
        {
            if (layer == null || string.IsNullOrEmpty(layer.Digest))
            {
                continue;
            }

            string label = string.IsNullOrEmpty(layer.Name) ? layer.Digest : layer.Name;
            string blobPath = GetBlobPath(layer.Digest);
            if (blobPath == null)
            {
                return "the manifest names " + label + " by '" + layer.Digest + "', which is not a digest";
            }

            var file = new FileInfo(blobPath);
            if (!file.Exists)
            {
                return "the file " + label + " is missing from " + blobPath;
            }
            if (file.Length != layer.Size)
            {
                return "the file " + label + " is "
                    + file.Length.ToString("N0", CultureInfo.InvariantCulture) + " bytes on disk where the manifest states "
                    + layer.Size.ToString("N0", CultureInfo.InvariantCulture)
                    + " (delete " + blobPath + " and download again)";
            }
        }

        return null;
    }

    /// <summary>
    /// The path a digest's file lies at, which is <c>&lt;store&gt;/blobs/sha256-&lt;hex&gt;</c>.
    /// </summary>
    /// <param name="digest">The digest as a manifest spells it.</param>
    /// <returns>The absolute path, or <see langword="null"/> when the digest is not well formed.</returns>
    private string GetBlobPath(string digest)
    {
        if (digest.Length != DigestPrefix.Length + Sha256HexLength
            || !digest.StartsWith(DigestPrefix, StringComparison.Ordinal))
        {
            return null;
        }

        for (int index = DigestPrefix.Length; index < digest.Length; index++)
        {
            if (!Uri.IsHexDigit(digest[index]))
            {
                return null;
            }
        }

        return Path.Combine(StoreDirectory, BlobsFolderName, "sha256-" + digest.Substring(DigestPrefix.Length));
    }

    /// <summary>
    /// Whether an exception is the store or the disk failing to read a model, as opposed to a mistake in
    /// the program or a cancellation.
    /// </summary>
    /// <param name="exception">The exception to classify.</param>
    /// <returns><see langword="true"/> when it is a read failure.</returns>
    private static bool IsStoreReadFailure(Exception exception)
    {
        return exception is ModelManagerException
            || exception is IOException
            || exception is UnauthorizedAccessException
            || exception is JsonException
            || exception is InvalidDataException;
    }

    /// <summary>Throws when the store has been disposed.</summary>
    /// <exception cref="ObjectDisposedException">The store has been disposed.</exception>
    private void ThrowIfDisposed()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
    }
}
