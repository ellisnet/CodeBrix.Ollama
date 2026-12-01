using System.Collections.Generic;
using SpeechModelTester.ModelManagement;

namespace SpeechModelTester.Tests;

/// <summary>
/// Acquired and prepared models made by hand, as a store that holds them would describe them, with file
/// paths that point nowhere - the runner in these tests is a fake and opens nothing.
/// </summary>
internal static class FakeModels
{
    /// <summary>
    /// A model whose every repository is "in the store".
    /// </summary>
    /// <param name="model">The model.</param>
    /// <param name="storeDirectory">The store folder it claims to be in.</param>
    /// <param name="downloaded">Whether to say this run downloaded it.</param>
    /// <returns>The acquired model.</returns>
    public static AcquiredModel Acquire(SpeechModelDefinition model, string storeDirectory, bool downloaded)
    {
        var repositories = new List<AcquiredRepository>();
        foreach (PinnedRepository repository in model.Repositories)
        {
            repositories.Add(new AcquiredRepository(repository, Present(repository, storeDirectory), downloaded));
        }

        return new AcquiredModel(model, storeDirectory, repositories);
    }

    /// <summary>
    /// A model prepared from what was acquired: the originals and nothing derived.
    /// </summary>
    /// <param name="acquired">The acquired model.</param>
    /// <param name="outcome">What the setup is to have done.</param>
    /// <param name="derived">The derived models the setup is to have made, or <see langword="null"/> for none.</param>
    /// <returns>The prepared model.</returns>
    public static PreparedModel Prepare(
        AcquiredModel acquired, SetupOutcome outcome, IEnumerable<PreparedComponent> derived = null)
    {
        var components = new List<PreparedComponent>();
        foreach (AcquiredRepository repository in acquired.Repositories)
        {
            components.Add(PreparedComponent.FromRepository(repository));
        }
        if (derived != null)
        {
            components.AddRange(derived);
        }

        return new PreparedModel(acquired, components, outcome);
    }

    /// <summary>
    /// What a store says about a repository it holds: a configuration and a weights file.
    /// </summary>
    /// <param name="repository">The repository.</param>
    /// <param name="storeDirectory">The store folder.</param>
    /// <returns>The inspection.</returns>
    private static StoredModelInspection Present(PinnedRepository repository, string storeDirectory)
    {
        string blobs = System.IO.Path.Combine(storeDirectory, "blobs");
        var files = new[]
        {
            new StoredFile("config.json", System.IO.Path.Combine(blobs, "sha256-" + new string('1', 64)), 100L),
            new StoredFile("model.safetensors", System.IO.Path.Combine(blobs, "sha256-" + new string('2', 64)), 1000L)
        };

        return new StoredModelInspection(
            repository.StoreName,
            StoredModelState.Present,
            "is in the store",
            repository.Revision,
            repository.LicenseId,
            repository.PageUrl,
            "pytorch",
            null,
            files,
            1100L);
    }
}
