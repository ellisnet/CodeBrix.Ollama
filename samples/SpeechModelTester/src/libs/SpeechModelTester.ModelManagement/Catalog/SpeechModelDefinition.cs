using System;
using System.Collections.Generic;

namespace SpeechModelTester.ModelManagement;

/// <summary>
/// One speech model this application knows: the name a settings file uses for it, the name to show a
/// person, and every original repository it needs, each pinned to a commit.
/// </summary>
public sealed class SpeechModelDefinition
{
    /// <summary>
    /// Describes a model, checking every argument, so that a definition that exists is one the
    /// application can act on.
    /// </summary>
    /// <param name="name">
    /// The name a settings file uses: lower-case letters, digits and hyphens, for example <c>maya1</c>.
    /// </param>
    /// <param name="displayName">The name to show a person.</param>
    /// <param name="publisher">Who publishes the model.</param>
    /// <param name="usesLanguage">Whether the model takes a language as well as a voice description.</param>
    /// <param name="repositories">Every repository the model needs, the speech model first.</param>
    /// <exception cref="ArgumentException">
    /// The name is not lower-case letters, digits and hyphens; the display name or the publisher is blank;
    /// there are no repositories; or two of them have the same role or the same store name.
    /// </exception>
    public SpeechModelDefinition(
        string name,
        string displayName,
        string publisher,
        bool usesLanguage,
        IReadOnlyList<PinnedRepository> repositories)
    {
        if (!IsValidName(name))
        {
            throw new ArgumentException(
                "A model name is lower-case letters, digits and hyphens; '" + name + "' is not.",
                nameof(name));
        }
        if (string.IsNullOrWhiteSpace(displayName))
        {
            throw new ArgumentException("A display name is required.", nameof(displayName));
        }
        if (string.IsNullOrWhiteSpace(publisher))
        {
            throw new ArgumentException("A publisher is required.", nameof(publisher));
        }
        if (repositories == null || repositories.Count == 0)
        {
            throw new ArgumentException("A model needs at least one repository.", nameof(repositories));
        }

        var roles = new HashSet<string>(StringComparer.Ordinal);
        var names = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        var copy = new List<PinnedRepository>(repositories.Count);
        foreach (PinnedRepository repository in repositories)
        {
            if (repository == null)
            {
                throw new ArgumentException("A repository cannot be null.", nameof(repositories));
            }
            if (!roles.Add(repository.Role))
            {
                throw new ArgumentException(
                    "Two repositories of " + name + " have the role '" + repository.Role + "'.",
                    nameof(repositories));
            }
            if (!names.Add(repository.StoreName))
            {
                throw new ArgumentException(
                    "Two repositories of " + name + " are the same: " + repository.StoreName + ".",
                    nameof(repositories));
            }
            copy.Add(repository);
        }

        Name = name;
        DisplayName = displayName;
        Publisher = publisher;
        UsesLanguage = usesLanguage;
        Repositories = copy.AsReadOnly();
    }

    /// <summary>Gets the name a settings file uses for the model.</summary>
    public string Name { get; }

    /// <summary>Gets the name to show a person.</summary>
    public string DisplayName { get; }

    /// <summary>Gets who publishes the model.</summary>
    public string Publisher { get; }

    /// <summary>
    /// Gets whether the model takes a language as well as a voice description. A language given to a
    /// model that does not take one is reported and ignored.
    /// </summary>
    public bool UsesLanguage { get; }

    /// <summary>Gets every repository the model needs, the speech model first. Never empty.</summary>
    public IReadOnlyList<PinnedRepository> Repositories { get; }

    /// <summary>Gets every byte of every repository the model needs, as the Hub listed them when pinned.</summary>
    public long ExpectedTotalBytes
    {
        get
        {
            long total = 0L;
            foreach (PinnedRepository repository in Repositories)
            {
                total += repository.ExpectedTotalBytes;
            }
            return total;
        }
    }

    /// <summary>
    /// Finds the repository that plays a role.
    /// </summary>
    /// <param name="role">One of the <see cref="ComponentRoles"/> values.</param>
    /// <returns>The repository, or <see langword="null"/> when the model has none in that role.</returns>
    public PinnedRepository FindRepository(string role)
    {
        foreach (PinnedRepository repository in Repositories)
        {
            if (string.Equals(repository.Role, role, StringComparison.Ordinal))
            {
                return repository;
            }
        }

        return null;
    }

    /// <summary>The name and the display name, for a log line or a test failure.</summary>
    /// <returns>The name followed by the display name and the publisher in brackets.</returns>
    public override string ToString()
    {
        return Name + " (" + DisplayName + " by " + Publisher + ")";
    }

    /// <summary>
    /// Whether a string can be a model name: lower-case letters, digits and hyphens, starting with a
    /// letter or a digit.
    /// </summary>
    /// <param name="name">The string to test, which may be <see langword="null"/>.</param>
    /// <returns><see langword="true"/> when it can.</returns>
    private static bool IsValidName(string name)
    {
        if (string.IsNullOrEmpty(name) || name[0] == '-')
        {
            return false;
        }

        foreach (char character in name)
        {
            bool allowed = (character >= 'a' && character <= 'z')
                || (character >= '0' && character <= '9')
                || character == '-';
            if (!allowed)
            {
                return false;
            }
        }

        return true;
    }
}
