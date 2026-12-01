using System;
using System.Collections.Generic;

namespace SpeechModelTester.ModelManagement;

/// <summary>
/// A model whose every original repository is in the store at its pinned commit: what the one-time setup
/// starts from.
/// </summary>
public sealed class AcquiredModel
{
    /// <summary>
    /// Records a model whose repositories are all in the store.
    /// </summary>
    /// <param name="model">The model.</param>
    /// <param name="storeDirectory">The store folder.</param>
    /// <param name="repositories">One entry per repository of the model, in the model's order.</param>
    /// <exception cref="ArgumentNullException">An argument is <see langword="null"/>.</exception>
    /// <exception cref="ArgumentException">The repositories are not exactly the model's own.</exception>
    public AcquiredModel(
        SpeechModelDefinition model,
        string storeDirectory,
        IReadOnlyList<AcquiredRepository> repositories)
    {
        ArgumentNullException.ThrowIfNull(model);
        ArgumentNullException.ThrowIfNull(storeDirectory);
        ArgumentNullException.ThrowIfNull(repositories);
        if (repositories.Count != model.Repositories.Count)
        {
            throw new ArgumentException(
                model.Name + " needs " + model.Repositories.Count + " repositories; " + repositories.Count
                    + " were supplied.",
                nameof(repositories));
        }
        for (int index = 0; index < repositories.Count; index++)
        {
            if (repositories[index] == null
                || !ReferenceEquals(repositories[index].Repository, model.Repositories[index]))
            {
                throw new ArgumentException(
                    "Repository " + index + " is not " + model.Repositories[index] + ".",
                    nameof(repositories));
            }
        }

        Model = model;
        StoreDirectory = storeDirectory;
        Repositories = new List<AcquiredRepository>(repositories).AsReadOnly();
    }

    /// <summary>Gets the model.</summary>
    public SpeechModelDefinition Model { get; }

    /// <summary>Gets the store folder.</summary>
    public string StoreDirectory { get; }

    /// <summary>Gets one entry per repository of the model, in the model's order.</summary>
    public IReadOnlyList<AcquiredRepository> Repositories { get; }

    /// <summary>Gets whether this run downloaded any of the repositories.</summary>
    public bool DownloadedAny
    {
        get
        {
            foreach (AcquiredRepository repository in Repositories)
            {
                if (repository.WasDownloaded)
                {
                    return true;
                }
            }
            return false;
        }
    }

    /// <summary>
    /// Finds the repository that plays a role.
    /// </summary>
    /// <param name="role">One of the <see cref="ComponentRoles"/> values.</param>
    /// <returns>The repository, or <see langword="null"/> when the model has none in that role.</returns>
    public AcquiredRepository FindRepository(string role)
    {
        foreach (AcquiredRepository repository in Repositories)
        {
            if (string.Equals(repository.Repository.Role, role, StringComparison.Ordinal))
            {
                return repository;
            }
        }

        return null;
    }
}
