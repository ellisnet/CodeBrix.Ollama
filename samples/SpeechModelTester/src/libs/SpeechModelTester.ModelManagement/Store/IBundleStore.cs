using System;
using System.Collections.Generic;
using System.Threading;
using System.Threading.Tasks;
using CodeBrix.Ollama.ModelManager;

namespace SpeechModelTester.ModelManagement;

/// <summary>
/// The narrow view of the model store that obtaining and preparing a speech model needs: look a name up,
/// ask the Hub what a pinned repository holds, and pull it. <see cref="ModelStoreBundleStore"/> is the one
/// implementation over CodeBrix.Ollama.ModelManager; the tests put a fake behind this seam so that nothing
/// they do reaches the network.
/// </summary>
public interface IBundleStore : IDisposable
{
    /// <summary>Gets the absolute path of the store folder.</summary>
    string StoreDirectory { get; }

    /// <summary>
    /// Gets the store itself, for the one-time setup to convert and export with (for example
    /// <see cref="IModelStore.ConvertToGgufAsync"/> and <see cref="IModelStore.ExportToOnnxAsync"/>). A fake
    /// may answer <see langword="null"/>.
    /// </summary>
    IModelStore Store { get; }

    /// <summary>
    /// Looks a name up in the store. It reads what is there and creates nothing - not a file, not a
    /// folder - so it is safe to call against a folder that does not exist yet.
    /// </summary>
    /// <param name="storeName">The name to look up.</param>
    /// <param name="expectedRevision">
    /// The commit the store's record must name for the model to count as present, or
    /// <see langword="null"/> to accept any record (which is right for a model the setup derived).
    /// </param>
    /// <param name="cancellationToken">A token that cancels the look.</param>
    /// <returns>What was found. A store that cannot be read is reported, not thrown.</returns>
    Task<StoredModelInspection> InspectAsync(
        string storeName,
        string expectedRevision,
        CancellationToken cancellationToken = default);

    /// <summary>
    /// Asks the Hub what a pinned repository holds, without downloading any of it.
    /// </summary>
    /// <param name="repository">The repository to list.</param>
    /// <param name="cancellationToken">A token that cancels the requests.</param>
    /// <returns>The number of files and bytes, and the licence the publisher states.</returns>
    /// <exception cref="ModelManagerException">The Hub could not be reached or refused the listing.</exception>
    Task<RepositoryListing> ListAsync(PinnedRepository repository, CancellationToken cancellationToken = default);

    /// <summary>
    /// Pulls a pinned repository into the store through the store's Hugging Face bundle pull, reporting
    /// progress in the store's own words. Nothing is requested until the enumerable is iterated.
    /// </summary>
    /// <param name="repository">The repository to pull.</param>
    /// <param name="cancellationToken">
    /// A token that cancels the pull. What has arrived stays where it is, so a later pull carries on.
    /// </param>
    /// <returns>The store's progress reports, ending with "success".</returns>
    IAsyncEnumerable<PullProgress> PullAsync(PinnedRepository repository, CancellationToken cancellationToken = default);
}
