using System;
using System.Collections.Generic;

namespace SpeechModelTester.Settings;

/// <summary>
/// The settings file cannot be used. Every problem found is listed, each one naming the key it is about,
/// so that one run is enough to see all that is wrong.
/// </summary>
internal sealed class SettingsException : Exception
{
    /// <summary>
    /// Raises the failure for one or more problems.
    /// </summary>
    /// <param name="settingsPath">The settings file, as an absolute path.</param>
    /// <param name="problems">Every problem, each a sentence fit to show a person.</param>
    public SettingsException(string settingsPath, IReadOnlyList<string> problems)
        : this(settingsPath, problems, null)
    {
    }

    /// <summary>
    /// Raises the failure for one or more problems, with the exception that caused them.
    /// </summary>
    /// <param name="settingsPath">The settings file, as an absolute path.</param>
    /// <param name="problems">Every problem, each a sentence fit to show a person.</param>
    /// <param name="innerException">The exception the problem was found through, or <see langword="null"/>.</param>
    public SettingsException(string settingsPath, IReadOnlyList<string> problems, Exception innerException)
        : base(BuildMessage(settingsPath, problems), innerException)
    {
        SettingsPath = settingsPath;
        Problems = problems ?? Array.Empty<string>();
    }

    /// <summary>Gets the settings file, as an absolute path.</summary>
    public string SettingsPath { get; }

    /// <summary>Gets every problem, each a sentence fit to show a person.</summary>
    public IReadOnlyList<string> Problems { get; }

    /// <summary>
    /// The message: the file, then one line per problem.
    /// </summary>
    /// <param name="settingsPath">The settings file.</param>
    /// <param name="problems">The problems.</param>
    /// <returns>The message.</returns>
    private static string BuildMessage(string settingsPath, IReadOnlyList<string> problems)
    {
        int count = problems?.Count ?? 0;
        string heading = "the settings file " + settingsPath + " is not valid ("
            + count + (count == 1 ? " problem):" : " problems):");
        return count == 0
            ? heading
            : heading + Environment.NewLine + "  - " + string.Join(Environment.NewLine + "  - ", problems);
    }
}
