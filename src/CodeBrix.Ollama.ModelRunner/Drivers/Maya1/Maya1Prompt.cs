using System;
using System.Collections.Generic;

namespace CodeBrix.Ollama.ModelRunner; //was previously: maya-research/maya1 README.md@b1b9b38 build_prompt (L442-458) and tokenization (L546);

/// <summary>
/// Builds Maya1's prompt exactly as the model card's reference code does, out of the token ids it builds by
/// hand and the tokens of the one piece of text in the middle.
/// </summary>
/// <remarks>
/// <para>
/// THE REFERENCE builds a STRING - <c>SOH + BOS + '&lt;description="D"&gt; T' + EOT + EOH + SOA + SOS</c> -
/// and tokenizes it with <c>add_special_tokens=False</c>. Added tokens are split out of a string BEFORE the
/// byte-pair encoder sees it, so no merge can cross one, and building the ids numerically around the
/// tokenized middle is the same sequence: <c>[128259, 128000] + tokens + [128009, 128260, 128261, 128257]</c>.
/// The middle is tokenized with no beginning-of-sequence token added (it is already the second id) and with
/// special-token parsing ON, because the expressive tags are CONTROL tokens and are only recognised then.
/// </para>
/// <para>
/// THE MIDDLE IS FORMATTED EXACTLY: <c>&lt;description="</c>, the description, <c>"&gt;</c>, one ASCII space,
/// the text. Nothing is trimmed or normalized, as in the reference.
/// </para>
/// <para>
/// TWO DELIBERATE DEPARTURES, both about input the reference never had to think about. A double quote inside
/// the description would end the attribute early and the reference does not escape it, so it is written as
/// a single quote instead (the publisher's only advice is not to nest quotes). And text that spells out one of
/// the model's own control tokens - <c>&lt;custom_token_2&gt;</c>, which is end-of-speech, or
/// <c>&lt;|eot_id|&gt;</c> - would become that token; the reference lets it, and this refuses it, naming it.
/// The twenty expressive tags are the one kind of special token the text may carry.
/// </para>
/// <para>
/// <see cref="Maya1Options.PrependExtraBos"/> puts one more <c>&lt;|begin_of_text|&gt;</c> in front of
/// everything: the sequence the publisher's code produced from November 2025 to October 2026, when its
/// tokenizer call still added one of its own. It is off by default, which is the current card.
/// </para>
/// </remarks>
internal static class Maya1Prompt
{
    /// <summary>The ids that open a prompt, before the description and the text.</summary>
    internal static readonly IReadOnlyList<int> Prefix = new[] { Maya1Vocabulary.StartOfHuman, Maya1Vocabulary.BeginningOfText };

    /// <summary>The ids that close a prompt, after the text.</summary>
    internal static readonly IReadOnlyList<int> Suffix = new[]
    {
        Maya1Vocabulary.EndOfText, Maya1Vocabulary.EndOfHuman, Maya1Vocabulary.StartOfAi, Maya1Vocabulary.StartOfSpeech,
    };

    /// <summary>
    /// The text in the middle of the prompt: <c>&lt;description="D"&gt; T</c>, with any double quote in the
    /// description written as a single quote.
    /// </summary>
    /// <param name="description">The voice description.</param>
    /// <param name="text">The text to speak.</param>
    /// <returns>The text to tokenize.</returns>
    internal static string FormatSegment(string description, string text)
    {
        if (description == null) throw new ArgumentNullException(nameof(description));
        if (text == null) throw new ArgumentNullException(nameof(text));

        return "<description=\"" + description.Replace('"', '\'') + "\"> " + text;
    }

    /// <summary>
    /// Frames the tokenized middle into the whole prompt, after refusing any control token in it other than the
    /// expressive tags.
    /// </summary>
    /// <param name="segment">The middle's tokens, tokenized with no beginning-of-sequence token and special-token parsing on.</param>
    /// <param name="prependExtraBos">Whether to put one more beginning-of-sequence token in front.</param>
    /// <param name="describe">Turns a refused token into its text, for the message; may be <see langword="null"/>.</param>
    /// <returns>The prompt's ids.</returns>
    /// <exception cref="ArgumentException">The middle is empty, or holds a control token the text may not carry.</exception>
    internal static int[] Frame(IReadOnlyList<int> segment, bool prependExtraBos, Func<int, string> describe = null)
    {
        if (segment == null) throw new ArgumentNullException(nameof(segment));
        if (segment.Count == 0) throw new ArgumentException("The text tokenized to nothing.", nameof(segment));

        foreach (int token in segment)
        {
            if (token < Maya1Vocabulary.FirstSpecial || Maya1Vocabulary.IsTag(token)) continue;

            string spelled = describe == null ? null : describe(token);
            throw new ArgumentException(
                $"The text or the voice description spells out Maya1's control token {token}"
                + (string.IsNullOrEmpty(spelled) ? string.Empty : $" ('{spelled}')")
                + ", which would change the prompt's structure rather than be spoken. Only the expressive tags "
                + "(such as <laugh>) may appear in the text; remove or reword it.",
                nameof(SpeechRequest.Text));
        }

        int extra = prependExtraBos ? 1 : 0;
        int[] prompt = new int[extra + Prefix.Count + segment.Count + Suffix.Count];
        int at = 0;

        if (prependExtraBos) prompt[at++] = Maya1Vocabulary.BeginningOfText;
        foreach (int token in Prefix) prompt[at++] = token;
        foreach (int token in segment) prompt[at++] = token;
        foreach (int token in Suffix) prompt[at++] = token;

        return prompt;
    }
}
