using System;
using System.Collections.Generic;
using System.Linq;

namespace CodeBrix.Ollama.ModelRunner; //was previously: ggml-org/llama.cpp tools/mtmd/mtmd-helper-gen.cpp@b12891 tts_lang_codes (L26-38) and QwenLM/Qwen3-TTS qwen3_tts_model.py@022e286 (language validation, L695-706);

/// <summary>
/// Qwen3-TTS's languages: the names its codec tokens carry (<c>&lt;|codec_language_english|&gt;</c>) against the
/// BCP-47 tags a <see cref="SpeechRequest"/> names them by, and the choice a request's language makes.
/// </summary>
/// <remarks>
/// <para>
/// THE MAPPING is upstream's own <c>tts_lang_codes</c> table, the one llama.cpp's <c>--tts-lang</c> uses:
/// zh chinese, en english, de german, it italian, pt portuguese, es spanish, ja japanese, ko korean, fr french,
/// ru russian. A language token whose name is not in it - a dialect a later checkpoint might add, say - has no
/// BCP-47 tag here, so it is not listed in <see cref="SpeechModelMetadata.Languages"/> and cannot be asked for.
/// </para>
/// <para>
/// NO LANGUAGE IS A LANGUAGE TOO. The reference turns a missing language into <c>"Auto"</c> and lays the codec
/// preamble out without a language row (<c>nothink</c> in place of <c>think</c>); a <see langword="null"/>
/// language and the string <c>auto</c> (any case) both choose that here.
/// </para>
/// </remarks>
internal static class Qwen3TtsLanguages
{
    /// <summary>The codec tokens' language names against their BCP-47 primary subtags.</summary>
    internal static readonly IReadOnlyDictionary<string, string> TagsByName = new Dictionary<string, string>(StringComparer.Ordinal)
    {
        ["chinese"] = "zh",
        ["english"] = "en",
        ["german"] = "de",
        ["italian"] = "it",
        ["portuguese"] = "pt",
        ["spanish"] = "es",
        ["japanese"] = "ja",
        ["korean"] = "ko",
        ["french"] = "fr",
        ["russian"] = "ru",
    };

    /// <summary>The tags of the languages a vocabulary carries, in the order of their codec ids.</summary>
    /// <param name="languages">The language tokens by name, to their ids.</param>
    /// <returns>The tags of the ones with a tag.</returns>
    internal static IReadOnlyList<string> Tags(IReadOnlyDictionary<string, int> languages)
    {
        if (languages == null) throw new ArgumentNullException(nameof(languages));

        return languages
            .Where(entry => TagsByName.ContainsKey(entry.Key))
            .OrderBy(entry => entry.Value)
            .Select(entry => TagsByName[entry.Key])
            .ToArray();
    }

    /// <summary>Whether a request's language leaves the choice to the model: <see langword="null"/>, or <c>auto</c> in any case.</summary>
    /// <param name="language">The request's language.</param>
    /// <returns>Whether it is automatic.</returns>
    internal static bool IsAuto(string language) =>
        language == null || string.Equals(language.Trim(), Qwen3TtsSpeechModel.AutoLanguage, StringComparison.OrdinalIgnoreCase);

    /// <summary>The language codec token a request selects, or <see langword="null"/> for automatic.</summary>
    /// <param name="language">The request's language.</param>
    /// <param name="languages">The vocabulary's language tokens by name.</param>
    /// <param name="metadata">The model, for the refusal's message.</param>
    /// <returns>The token id, or <see langword="null"/>.</returns>
    /// <exception cref="ArgumentException">The language is not one the model speaks.</exception>
    internal static int? Select(string language, IReadOnlyDictionary<string, int> languages, SpeechModelMetadata metadata)
    {
        if (IsAuto(language)) return null;

        SpeechLanguage.Require(language, metadata);
        string primary = SpeechLanguage.Primary(language);

        foreach (KeyValuePair<string, string> entry in TagsByName)
        {
            if (!string.Equals(entry.Value, primary, StringComparison.OrdinalIgnoreCase)) continue;
            if (languages.TryGetValue(entry.Key, out int id)) return id;
        }

        // SpeechLanguage.Require has accepted it, so the metadata lists it, so the vocabulary carries it.
        throw new ArgumentException($"The language '{language}' has no codec token in this model.", nameof(SpeechRequest.Language));
    }
}
