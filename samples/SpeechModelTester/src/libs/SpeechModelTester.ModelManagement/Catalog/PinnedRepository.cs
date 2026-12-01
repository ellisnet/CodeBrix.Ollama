using System;
using CodeBrix.Ollama.ModelManager;

namespace SpeechModelTester.ModelManagement;

/// <summary>
/// One Hugging Face repository a speech model needs, pinned to one commit, so that the same settings file
/// always gets the same weights: the publisher's own repository and nothing converted by anyone else.
/// </summary>
/// <remarks>
/// <para>
/// The store keeps the repository under the name <c>hf.co/&lt;namespace&gt;/&lt;repository&gt;:&lt;commit&gt;</c>,
/// so the commit is part of the name itself: two pins of one repository are two models in the store, and a
/// later pin never overwrites an earlier one. The pull is asked for with the same commit as its revision,
/// and the store's Hugging Face listing refuses to swap a pinned commit for another one.
/// </para>
/// <para>
/// The licence and the sizes are what the publisher stated when the pin was taken. They are REPORTED and
/// compared with what the Hub states at download time; nothing here enforces them.
/// </para>
/// </remarks>
public sealed class PinnedRepository
{
    /// <summary>The host the store names a Hugging Face repository under.</summary>
    public const string HubHost = "hf.co";

    /// <summary>The number of hexadecimal characters in a git commit identifier.</summary>
    public const int CommitLength = 40;

    /// <summary>How many characters of the commit a person is shown where the whole one would not fit.</summary>
    public const int ShortCommitLength = 12;

    /// <summary>
    /// Describes a pinned repository, checking every argument, so that a pin that exists is one a pull can
    /// be started from.
    /// </summary>
    /// <param name="repository">The repository as <c>&lt;namespace&gt;/&lt;repository&gt;</c>.</param>
    /// <param name="revision">The full forty-character commit identifier, in lower case.</param>
    /// <param name="role">
    /// What the repository is to the model, one of the <see cref="ComponentRoles"/> values, so that the
    /// setup and the runner can find it without knowing its name.
    /// </param>
    /// <param name="description">A few words a person is shown, for example "SNAC 24 kHz audio decoder".</param>
    /// <param name="licenseId">The licence identifier the publisher stated when the pin was taken.</param>
    /// <param name="expectedTotalBytes">Every byte of the repository at that commit.</param>
    /// <param name="expectedFileCount">How many files the repository holds at that commit.</param>
    /// <exception cref="ArgumentException">
    /// The repository is not <c>&lt;namespace&gt;/&lt;repository&gt;</c>, the revision is not a full commit,
    /// the role or the description is blank, or the store name the two make does not parse.
    /// </exception>
    /// <exception cref="ArgumentOutOfRangeException">A size or a count is negative.</exception>
    public PinnedRepository(
        string repository,
        string revision,
        string role,
        string description,
        string licenseId,
        long expectedTotalBytes,
        int expectedFileCount)
    {
        if (string.IsNullOrWhiteSpace(repository) || repository.Split('/').Length != 2
            || repository.StartsWith('/') || repository.EndsWith('/'))
        {
            throw new ArgumentException(
                "A repository is written <namespace>/<repository>; '" + repository + "' is not.",
                nameof(repository));
        }
        if (!IsFullCommit(revision))
        {
            throw new ArgumentException(
                "A pin is a full forty-character commit in lower-case hexadecimal; '" + revision + "' is not.",
                nameof(revision));
        }
        if (string.IsNullOrWhiteSpace(role))
        {
            throw new ArgumentException("A role is required.", nameof(role));
        }
        if (string.IsNullOrWhiteSpace(description))
        {
            throw new ArgumentException("A description is required.", nameof(description));
        }
        if (expectedTotalBytes < 0L)
        {
            throw new ArgumentOutOfRangeException(
                nameof(expectedTotalBytes), expectedTotalBytes, "The expected size cannot be negative.");
        }
        if (expectedFileCount < 0)
        {
            throw new ArgumentOutOfRangeException(
                nameof(expectedFileCount), expectedFileCount, "The expected file count cannot be negative.");
        }

        Repository = repository;
        Revision = revision;
        Role = role;
        Description = description;
        LicenseId = string.IsNullOrWhiteSpace(licenseId) ? null : licenseId;
        ExpectedTotalBytes = expectedTotalBytes;
        ExpectedFileCount = expectedFileCount;
        StoreName = HubHost + "/" + repository + ":" + revision;

        if (!ModelName.TryParse(StoreName, out ModelName parsed) || !parsed.IsFullyQualified)
        {
            throw new ArgumentException(
                "The store name '" + StoreName + "' is not a valid, fully qualified model name.",
                nameof(repository));
        }
    }

    /// <summary>Gets the repository as <c>&lt;namespace&gt;/&lt;repository&gt;</c>.</summary>
    public string Repository { get; }

    /// <summary>Gets the full commit identifier the repository is pinned to.</summary>
    public string Revision { get; }

    /// <summary>Gets the first <see cref="ShortCommitLength"/> characters of the commit.</summary>
    public string ShortRevision
    {
        get { return Revision.Substring(0, ShortCommitLength); }
    }

    /// <summary>Gets what the repository is to the model; one of the <see cref="ComponentRoles"/> values.</summary>
    public string Role { get; }

    /// <summary>Gets the few words a person is shown about the repository.</summary>
    public string Description { get; }

    /// <summary>
    /// Gets the licence identifier the publisher stated when the pin was taken, or <see langword="null"/>
    /// when none was stated.
    /// </summary>
    public string LicenseId { get; }

    /// <summary>Gets every byte of the repository at the pinned commit, as the Hub listed it.</summary>
    public long ExpectedTotalBytes { get; }

    /// <summary>Gets how many files the repository holds at the pinned commit, as the Hub listed it.</summary>
    public int ExpectedFileCount { get; }

    /// <summary>
    /// Gets the name the store keeps the repository under:
    /// <c>hf.co/&lt;namespace&gt;/&lt;repository&gt;:&lt;commit&gt;</c>.
    /// </summary>
    public string StoreName { get; }

    /// <summary>Gets the repository's page on the Hub, which is where its licence is stated.</summary>
    public string PageUrl
    {
        get { return "https://" + HuggingFaceHubSource.HubHost + "/" + Repository; }
    }

    /// <summary>
    /// Describes the repository in the store's own vocabulary: a Hugging Face bundle at the pinned commit,
    /// with every file the publisher keeps there.
    /// </summary>
    /// <returns>The definition a pull is started from.</returns>
    public BundleDefinition ToBundleDefinition()
    {
        return BundleDefinition.ForHuggingFace(
            StoreName,
            Repository,
            Revision,
            FileFilter.Default,
            LicenseId == null ? LicenseRecord.None : new LicenseRecord(LicenseId, PageUrl, null),
            Description);
    }

    /// <summary>The repository and the commit, for a log line or a test failure.</summary>
    /// <returns>The repository, an at sign and the full commit.</returns>
    public override string ToString()
    {
        return Repository + "@" + Revision;
    }

    /// <summary>
    /// Whether a string is a full commit identifier: forty lower-case hexadecimal characters.
    /// </summary>
    /// <param name="value">The string to test, which may be <see langword="null"/>.</param>
    /// <returns><see langword="true"/> when it is one.</returns>
    public static bool IsFullCommit(string value)
    {
        if (value == null || value.Length != CommitLength)
        {
            return false;
        }

        foreach (char character in value)
        {
            bool digit = character >= '0' && character <= '9';
            bool letter = character >= 'a' && character <= 'f';
            if (!digit && !letter)
            {
                return false;
            }
        }

        return true;
    }
}
