using System;
using System.Collections.Generic;
using System.Text;

namespace SpeechModelTester.ModelRunning;

/// <summary>
/// The languages a speech model takes, and every way a settings file may name one. Each becomes the form
/// ModelRunner is handed: a BCP-47 primary language subtag ("en"), or "auto".
/// </summary>
/// <remarks>
/// <para>
/// ACCEPTED, in any case and with spaces around them ignored: "auto", which leaves the language to the model;
/// a code ("en"); a code with a region or script ("en-US", "en_GB", "zh-Hans" - only the code before the first
/// hyphen or underscore counts, which is how ModelRunner compares them too); and the language's English name
/// ("English", "Chinese"), because that is how the publishers' own examples write it - Qwen's model card
/// calls <c>generate_voice_design(language="Chinese")</c>.
/// </para>
/// <para>
/// Anything else is refused before anything is downloaded, set up or loaded, with every language the model
/// takes listed. A language left out is handed on as nothing, which ModelRunner treats as "auto".
/// </para>
/// </remarks>
public sealed class SpeechLanguageSet
{
    /// <summary>The value that leaves the language to the model.</summary>
    public const string Auto = "auto";

    private static readonly char[] SubtagSeparators = { '-', '_' };

    private readonly List<KeyValuePair<string, string>> _languages;

    /// <summary>
    /// Describes the languages of one model.
    /// </summary>
    /// <param name="modelName">The model, for messages.</param>
    /// <param name="languages">
    /// Each language as (code, English name), in the order a person is shown them, for example ("en", "English").
    /// </param>
    /// <exception cref="ArgumentException">
    /// The model name is blank; there are no languages; a code is not two or three lower-case letters; a name is
    /// blank; or a code or a name is listed twice.
    /// </exception>
    public SpeechLanguageSet(string modelName, IEnumerable<KeyValuePair<string, string>> languages)
    {
        if (string.IsNullOrWhiteSpace(modelName))
        {
            throw new ArgumentException("A model name is required.", nameof(modelName));
        }
        ArgumentNullException.ThrowIfNull(languages);

        var codes = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        var names = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        _languages = new List<KeyValuePair<string, string>>();
        foreach (KeyValuePair<string, string> language in languages)
        {
            if (!IsCode(language.Key))
            {
                throw new ArgumentException(
                    "A language code is two or three lower-case letters; '" + language.Key + "' is not.", nameof(languages));
            }
            if (string.IsNullOrWhiteSpace(language.Value))
            {
                throw new ArgumentException("The language '" + language.Key + "' needs a name.", nameof(languages));
            }
            if (!codes.Add(language.Key) || !names.Add(language.Value.Trim()))
            {
                throw new ArgumentException(
                    "The language " + language.Key + " (" + language.Value + ") is listed twice.", nameof(languages));
            }
            _languages.Add(new KeyValuePair<string, string>(language.Key, language.Value.Trim()));
        }
        if (_languages.Count == 0)
        {
            throw new ArgumentException("A language set needs at least one language.", nameof(languages));
        }

        ModelName = modelName;
        var allCodes = new List<string>(_languages.Count);
        foreach (KeyValuePair<string, string> language in _languages)
        {
            allCodes.Add(language.Key);
        }
        Codes = allCodes.AsReadOnly();
    }

    /// <summary>Gets the model the languages are of.</summary>
    public string ModelName { get; }

    /// <summary>Gets every language's code, in the order a person is shown them.</summary>
    public IReadOnlyList<string> Codes { get; }

    /// <summary>
    /// The English name of a language.
    /// </summary>
    /// <param name="code">The code, in any case.</param>
    /// <returns>The name, or <see langword="null"/> when the model does not take that language.</returns>
    public string NameOf(string code)
    {
        foreach (KeyValuePair<string, string> language in _languages)
        {
            if (string.Equals(language.Key, code, StringComparison.OrdinalIgnoreCase))
            {
                return language.Value;
            }
        }

        return null;
    }

    /// <summary>
    /// Turns a language as a settings file names it into what ModelRunner is handed.
    /// </summary>
    /// <param name="language">The language as written, or <see langword="null"/> for none.</param>
    /// <param name="resolved">
    /// The code, <see cref="Auto"/>, or <see langword="null"/> when none was given; <see langword="null"/>
    /// when the language is refused as well.
    /// </param>
    /// <returns><see langword="true"/> when the language is one the model takes, or none was given.</returns>
    public bool TryResolve(string language, out string resolved)
    {
        resolved = null;
        if (language == null)
        {
            return true;
        }

        string written = language.Trim();
        if (written.Length == 0)
        {
            return false;
        }
        if (string.Equals(written, Auto, StringComparison.OrdinalIgnoreCase))
        {
            resolved = Auto;
            return true;
        }

        foreach (KeyValuePair<string, string> entry in _languages)
        {
            if (string.Equals(written, entry.Value, StringComparison.OrdinalIgnoreCase))
            {
                resolved = entry.Key;
                return true;
            }
        }

        int end = written.IndexOfAny(SubtagSeparators);
        string primary = end < 0 ? written : written.Substring(0, end);
        foreach (KeyValuePair<string, string> entry in _languages)
        {
            if (string.Equals(primary, entry.Key, StringComparison.OrdinalIgnoreCase))
            {
                resolved = entry.Key;
                return true;
            }
        }

        return false;
    }

    /// <summary>
    /// Turns a language as a settings file names it into what ModelRunner is handed, refusing one the model
    /// does not take.
    /// </summary>
    /// <param name="language">The language as written, or <see langword="null"/> for none.</param>
    /// <returns>The code, <see cref="Auto"/>, or <see langword="null"/> when none was given.</returns>
    /// <exception cref="SpeechRunningException">
    /// <see cref="SpeechRunningFailure.InvalidSetting"/>: the model does not take the language.
    /// </exception>
    public string Resolve(string language)
    {
        if (TryResolve(language, out string resolved))
        {
            return resolved;
        }

        throw new SpeechRunningException(DescribeRefusal(language) + ".", SpeechRunningFailure.InvalidSetting);
    }

    /// <summary>
    /// Every language the model takes, as a person reads it.
    /// </summary>
    /// <returns>For example "auto (the model decides), en (English), de (German)".</returns>
    public string Describe()
    {
        var text = new StringBuilder(Auto).Append(" (the model decides)");
        foreach (KeyValuePair<string, string> language in _languages)
        {
            text.Append(", ").Append(language.Key).Append(" (").Append(language.Value).Append(')');
        }
        return text.ToString();
    }

    /// <summary>
    /// The problem with a language the model does not take, in the settings file's words, without a full stop.
    /// </summary>
    /// <param name="language">The language as written.</param>
    /// <returns>The problem.</returns>
    internal string DescribeRefusal(string language)
    {
        return "'language' must be one " + ModelName + " speaks - " + Describe()
            + ", written as the code or the English name - and \"" + language + "\" is not";
    }

    private static bool IsCode(string code)
    {
        if (code == null || code.Length < 2 || code.Length > 3)
        {
            return false;
        }

        foreach (char character in code)
        {
            if (character < 'a' || character > 'z')
            {
                return false;
            }
        }
        return true;
    }
}
