using System;
using System.Collections.Generic;

namespace CodeBrix.Ollama.ModelRunner; //was previously: QwenLM/Qwen3-TTS qwen_tts/core/models/modeling_qwen3_tts.py@022e286 Qwen3TTSForConditionalGeneration.generate (L2022-2237) and qwen_tts/inference/qwen3_tts_model.py@022e286 (_build_assistant_text L269-270, _build_instruct_text L275-276);

/// <summary>
/// Builds Qwen3-TTS's talker prompt exactly as the reference's VoiceDesign inference does - non-streaming, its
/// default - out of the tokens of the two strings it tokenizes and the ids it adds by hand.
/// </summary>
/// <remarks>
/// <para>
/// THE TWO STRINGS. The reference tokenizes <c>&lt;|im_start|&gt;assistant\n{text}&lt;|im_end|&gt;\n&lt;|im_start|&gt;assistant\n</c>
/// and, when there is a description, <c>&lt;|im_start|&gt;user\n{description}&lt;|im_end|&gt;\n</c>, with special
/// tokens parsed and none added. The first three tokens of the text string are the role
/// (<c>&lt;|im_start|&gt;</c>, <c>assistant</c>, <c>\n</c>) and its slice <c>[3:-5]</c> is the text; the whole
/// description string is used. The slices are taken blind, as the reference takes them.
/// </para>
/// <para>
/// THE ROWS, for a description of m tokens and a text of n (P is a text-side row, C a codec-side one):
/// <list type="number">
/// <item>m rows <c>P(description token)</c>, no codec side (L2076-2080);</item>
/// <item>3 rows <c>P(role token)</c>, no codec side (L2177-2179);</item>
/// <item>the codec preamble with <c>P(tts_pad)</c> on the text side: <c>think, think_bos, language, think_eos</c>
/// when a language is given, <c>nothink, think_bos, think_eos</c> when it is left to the model (L2135-2147,
/// L2182-2186); no speaker row, because VoiceDesign has none (L2088-2089, L2166-2168);</item>
/// <item><c>P(tts_bos) + C(codec_pad)</c>, the last row of the preamble block (L2182-2186);</item>
/// <item>n rows <c>P(text token) + C(codec_pad)</c>, then <c>P(tts_eos) + C(codec_pad)</c> (L2203-2227);</item>
/// <item><c>P(tts_pad) + C(codec_bos)</c>, whose output is the first frame's logits.</item>
/// </list>
/// m + n + 10 rows with a language, m + n + 9 without. Every generated frame is then fed back with
/// <c>P(tts_pad)</c> on its text side, the non-streaming <c>trailing_text_hidden</c> (L2227).
/// </para>
/// <para>
/// ONE DELIBERATE DEPARTURE, about input the reference never had to think about: text or a description that
/// spells out one of the model's added tokens - <c>&lt;|im_end|&gt;</c>, <c>&lt;tts_pad&gt;</c>, a codec token -
/// would become that token and change the prompt's structure. The reference lets it; this refuses it, naming it.
/// </para>
/// </remarks>
internal static class Qwen3TtsPrompt
{
    /// <summary>What the description is wrapped in before it is tokenized: the start of a user turn.</summary>
    internal const string DescriptionPrefix = "<|im_start|>user\n";

    /// <summary>What closes the description's turn.</summary>
    internal const string DescriptionSuffix = "<|im_end|>\n";

    /// <summary>What the text is wrapped in before it is tokenized: the start of an assistant turn.</summary>
    internal const string TextPrefix = "<|im_start|>assistant\n";

    /// <summary>What closes the text's turn and opens the next assistant turn.</summary>
    internal const string TextSuffix = "<|im_end|>\n<|im_start|>assistant\n";

    /// <summary>The role tokens at the front of the tokenized text string: <c>&lt;|im_start|&gt;</c>, <c>assistant</c>, <c>\n</c>.</summary>
    internal const int RoleTokens = 3;

    /// <summary>The tokens after the text in the tokenized text string: <c>&lt;|im_end|&gt; \n &lt;|im_start|&gt; assistant \n</c>.</summary>
    internal const int TextTrailerTokens = 5;

    /// <summary>The tokens after the description in the tokenized description string: <c>&lt;|im_end|&gt; \n</c>.</summary>
    internal const int DescriptionTrailerTokens = 2;

    /// <summary>The string the description is tokenized as.</summary>
    /// <param name="description">The voice description.</param>
    /// <returns>The string.</returns>
    internal static string FormatDescription(string description)
    {
        if (description == null) throw new ArgumentNullException(nameof(description));
        return DescriptionPrefix + description + DescriptionSuffix;
    }

    /// <summary>The string the text is tokenized as.</summary>
    /// <param name="text">The text to speak.</param>
    /// <returns>The string.</returns>
    internal static string FormatText(string text)
    {
        if (text == null) throw new ArgumentNullException(nameof(text));
        return TextPrefix + text + TextSuffix;
    }

    /// <summary>How many rows a prompt has.</summary>
    /// <param name="descriptionTokens">The description string's token count; 0 for no description.</param>
    /// <param name="textTokens">The text string's token count, role and trailer included.</param>
    /// <param name="hasLanguage">Whether a language is given.</param>
    /// <returns>The row count.</returns>
    internal static int RowCount(int descriptionTokens, int textTokens, bool hasLanguage) =>
        descriptionTokens + textTokens - TextTrailerTokens + (hasLanguage ? 4 : 3) + 3;

    /// <summary>Builds the rows.</summary>
    /// <param name="descriptionTokens">The tokens of <see cref="FormatDescription"/>, or <see langword="null"/> or empty for no description.</param>
    /// <param name="textTokens">The tokens of <see cref="FormatText"/>.</param>
    /// <param name="language">The language codec token, or <see langword="null"/> to leave the language to the model.</param>
    /// <param name="vocabulary">The model's ids.</param>
    /// <param name="describe">Turns a refused token into its text, for the message; may be <see langword="null"/>.</param>
    /// <returns>The rows, in order.</returns>
    /// <exception cref="ArgumentException">
    /// The text tokenized to nothing, or the text or the description holds one of the model's added tokens.
    /// </exception>
    internal static Qwen3TtsRow[] Build(
        IReadOnlyList<int> descriptionTokens,
        IReadOnlyList<int> textTokens,
        int? language,
        Qwen3TtsVocabulary vocabulary,
        Func<int, string> describe = null)
    {
        if (textTokens == null) throw new ArgumentNullException(nameof(textTokens));
        if (vocabulary == null) throw new ArgumentNullException(nameof(vocabulary));

        int textEnd = textTokens.Count - TextTrailerTokens;
        if (textEnd <= RoleTokens)
        {
            throw new ArgumentException("The text tokenized to nothing; there is nothing to speak.", nameof(SpeechRequest.Text));
        }

        RequireNoSpecialTokens(textTokens, RoleTokens, textEnd, vocabulary, describe, "text", nameof(SpeechRequest.Text));

        int descriptionCount = descriptionTokens?.Count ?? 0;
        if (descriptionCount > 0)
        {
            RequireNoSpecialTokens(descriptionTokens, RoleTokens, descriptionCount - DescriptionTrailerTokens, vocabulary, describe,
                "voice description", nameof(SpeechRequest.VoiceDescription));
        }

        List<Qwen3TtsRow> rows = new List<Qwen3TtsRow>(RowCount(descriptionCount, textTokens.Count, language.HasValue));

        // 1. The description, every token of its string, text side only.
        for (int i = 0; i < descriptionCount; i++) rows.Add(Qwen3TtsRow.TextOnly(descriptionTokens[i]));

        // 2. The role: <|im_start|> assistant \n, text side only.
        for (int i = 0; i < RoleTokens; i++) rows.Add(Qwen3TtsRow.TextOnly(textTokens[i]));

        // 3. The codec preamble, every row with tts_pad on the text side.
        if (language.HasValue)
        {
            rows.Add(new Qwen3TtsRow(vocabulary.TtsPad, vocabulary.Codec(Qwen3TtsVocabulary.ThinkCode)));
            rows.Add(new Qwen3TtsRow(vocabulary.TtsPad, vocabulary.Codec(Qwen3TtsVocabulary.ThinkBosCode)));
            rows.Add(new Qwen3TtsRow(vocabulary.TtsPad, language.Value));
            rows.Add(new Qwen3TtsRow(vocabulary.TtsPad, vocabulary.Codec(Qwen3TtsVocabulary.ThinkEosCode)));
        }
        else
        {
            rows.Add(new Qwen3TtsRow(vocabulary.TtsPad, vocabulary.Codec(Qwen3TtsVocabulary.NoThinkCode)));
            rows.Add(new Qwen3TtsRow(vocabulary.TtsPad, vocabulary.Codec(Qwen3TtsVocabulary.ThinkBosCode)));
            rows.Add(new Qwen3TtsRow(vocabulary.TtsPad, vocabulary.Codec(Qwen3TtsVocabulary.ThinkEosCode)));
        }

        // 4. The preamble block's last row: the text begins, the codec pads.
        int codecPad = vocabulary.Codec(Qwen3TtsVocabulary.CodecPadCode);
        rows.Add(new Qwen3TtsRow(vocabulary.TtsBos, codecPad));

        // 5. The whole text, then its end, each over the codec pad.
        for (int i = RoleTokens; i < textEnd; i++) rows.Add(new Qwen3TtsRow(textTokens[i], codecPad));
        rows.Add(new Qwen3TtsRow(vocabulary.TtsEos, codecPad));

        // 6. The codec begins: this row's output is the first frame's logits.
        rows.Add(new Qwen3TtsRow(vocabulary.TtsPad, vocabulary.Codec(Qwen3TtsVocabulary.CodecBosCode)));

        return rows.ToArray();
    }

    /// <summary>Refuses an added token in the part of a tokenized string the caller wrote.</summary>
    private static void RequireNoSpecialTokens(
        IReadOnlyList<int> tokens, int start, int end, Qwen3TtsVocabulary vocabulary, Func<int, string> describe,
        string what, string parameter)
    {
        for (int i = Math.Max(0, start); i < end; i++)
        {
            int token = tokens[i];
            if (token < vocabulary.FirstSpecial) continue;

            string spelled = describe == null ? null : describe(token);
            throw new ArgumentException(
                $"The {what} spells out Qwen3-TTS's control token {token}"
                + (string.IsNullOrEmpty(spelled) ? string.Empty : $" ('{spelled}')")
                + ", which would change the prompt's structure rather than be spoken. Remove or reword it.",
                parameter);
        }
    }
}
