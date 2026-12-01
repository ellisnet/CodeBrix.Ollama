using System;
using System.Collections.Generic;

namespace CodeBrix.Ollama.ModelRunner;

/// <summary>
/// How <see cref="SpeechRequest.Language"/> is held to a model's <see cref="SpeechModelMetadata.Languages"/>:
/// by the tag's primary language subtag, ignoring case, so that <c>en</c>, <c>EN</c>, <c>en-GB</c> and
/// <c>en_US</c> all name English.
/// </summary>
internal static class SpeechLanguage
{
    private static readonly char[] Separators = { '-', '_' };

    /// <summary>Refuses a language the model does not accept.</summary>
    /// <param name="language">The request's language, or <see langword="null"/> for none.</param>
    /// <param name="metadata">The model.</param>
    /// <exception cref="ArgumentException">The language is blank, or is not one the model lists.</exception>
    internal static void Require(string language, SpeechModelMetadata metadata)
    {
        if (language == null) return;

        string primary = Primary(language);
        if (primary.Length == 0)
        {
            throw new ArgumentException(
                "A language, when one is given, is a BCP-47 tag such as 'en'; leave it null to let the model decide.",
                nameof(SpeechRequest.Language));
        }

        foreach (string accepted in metadata.Languages)
        {
            if (string.Equals(primary, Primary(accepted), StringComparison.OrdinalIgnoreCase)) return;
        }

        string listed = metadata.Languages.Count == 0 ? "none" : string.Join(", ", metadata.Languages);
        throw new ArgumentException(
            $"The {metadata.Kind} speech model does not speak '{language}'. The languages it accepts are: {listed}.",
            nameof(SpeechRequest.Language));
    }

    /// <summary>The primary language subtag of a tag: everything before the first '-' or '_', trimmed.</summary>
    /// <param name="tag">The tag.</param>
    /// <returns>The subtag, which may be empty.</returns>
    internal static string Primary(string tag)
    {
        string trimmed = tag.Trim();
        int end = trimmed.IndexOfAny(Separators);
        return end < 0 ? trimmed : trimmed.Substring(0, end);
    }

    /// <summary>The list form of one language, for a model that speaks one.</summary>
    /// <param name="language">The language.</param>
    /// <returns>The list.</returns>
    internal static IReadOnlyList<string> Only(string language) => new[] { language };
}
