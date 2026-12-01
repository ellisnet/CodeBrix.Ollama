using System;
using System.Text;

namespace CodeBrix.Ollama.ModelRunner; //was previously: OpenBMB/VoxCPM src/voxcpm/cli.py@300e426 (build_final_text, L68-70) and src/voxcpm/core.py@300e426 (_generate's text preparation);

/// <summary>
/// The text VoxCPM2 is given for a voice-design synthesis: the description in parentheses in front of the words,
/// with the whitespace the publisher's <c>generate</c> collapses collapsed.
/// </summary>
/// <remarks>
/// <para>
/// THE DESCRIPTION. The publisher's command line builds the text as <c>f"({control}){text}"</c> after
/// <c>control = (control or "").strip()</c>, and uses the text alone when the stripped description is empty
/// (<c>cli.py</c> L68-70); the model card writes the same form, <c>"(A young woman, gentle and sweet voice)Hello,
/// welcome to VoxCPM2!"</c>. So: ASCII parentheses, no space between the closing parenthesis and the text, the
/// description stripped of surrounding whitespace, the text not stripped. Nothing in the model's code parses the
/// parentheses; they are ordinary text the model was trained on.
/// </para>
/// <para>
/// THE WHITESPACE. <c>VoxCPM.generate</c> then replaces every <c>"\n"</c> with a space and collapses every run of
/// whitespace to one space, <c>re.sub(r"\s+", " ", text)</c>, without stripping. Python's <c>\s</c> on a string is
/// <c>str.isspace()</c>, which is .NET's <see cref="char.IsWhiteSpace(char)"/> plus U+001C to U+001F; this class
/// uses exactly that set. The text normalizer the publisher offers (<c>normalize=True</c>) is off by default and
/// is not implemented here.
/// </para>
/// </remarks>
internal static class VoxCpm2Prompt
{
    /// <summary>The text the model is given for a description and the words to speak.</summary>
    /// <param name="description">The voice description, or <see langword="null"/> or blank for none.</param>
    /// <param name="text">The words to speak.</param>
    /// <returns>The prepared text: <c>(description)text</c> or <c>text</c>, whitespace collapsed.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="text"/> is <see langword="null"/>.</exception>
    internal static string Build(string description, string text)
    {
        if (text == null) throw new ArgumentNullException(nameof(text));

        string control = Strip(description ?? string.Empty);
        string combined = control.Length == 0 ? text : "(" + control + ")" + text;
        return Collapse(combined);
    }

    /// <summary>
    /// <c>text.replace("\n", " ")</c> followed by <c>re.sub(r"\s+", " ", text)</c>: every run of whitespace, by
    /// Python's definition, becomes one space. Nothing is stripped.
    /// </summary>
    /// <param name="text">The text.</param>
    /// <returns>The collapsed text.</returns>
    internal static string Collapse(string text)
    {
        StringBuilder builder = new StringBuilder(text.Length);
        bool inRun = false;
        foreach (char character in text)
        {
            if (IsPythonWhiteSpace(character))
            {
                if (!inRun) builder.Append(' ');
                inRun = true;
                continue;
            }

            inRun = false;
            builder.Append(character);
        }

        return builder.ToString();
    }

    /// <summary>Python's <c>str.strip()</c> with no argument: whitespace, by Python's definition, off both ends.</summary>
    /// <param name="text">The text.</param>
    /// <returns>The stripped text.</returns>
    internal static string Strip(string text)
    {
        int start = 0;
        int end = text.Length;
        while (start < end && IsPythonWhiteSpace(text[start])) start++;
        while (end > start && IsPythonWhiteSpace(text[end - 1])) end--;
        return text.Substring(start, end - start);
    }

    /// <summary>
    /// Python's <c>str.isspace()</c> for one character: general category Zs, or bidirectional class WS, B or S.
    /// That is .NET's <see cref="char.IsWhiteSpace(char)"/> together with the four separators U+001C to U+001F.
    /// </summary>
    /// <param name="character">The character.</param>
    /// <returns>Whether Python calls it whitespace.</returns>
    internal static bool IsPythonWhiteSpace(char character) =>
        char.IsWhiteSpace(character) || (character >= '\u001C' && character <= '\u001F');
}
