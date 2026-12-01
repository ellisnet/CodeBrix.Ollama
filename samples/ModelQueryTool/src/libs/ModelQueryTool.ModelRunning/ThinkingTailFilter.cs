using System;

namespace ModelQueryTool.ModelRunning;

/// <summary>
/// Removes the stray "cw" that Qwen 3.5 models write at the very end of their reasoning, just before they close
/// it, so that it does not appear on screen glued to the last word of the reasoning.
/// </summary>
/// <remarks>
/// <para>
/// WHY THIS EXISTS. Qwen 3.5 has a known quirk: at the end of its reasoning, instead of a plain period it often
/// writes the token ".c" (token id 508 in its vocabulary) followed by the token "w" (id 86), and only then the
/// newline and the closing "&lt;/think&gt;" (id 248069). In this application that showed up as the last line of
/// the dimmed reasoning reading, for example, "Let's write the response.cw". It is the MODEL writing those
/// tokens, not this application or CodeBrix.Ollama.ModelRunner mishandling them: the token ids were checked
/// against the model file's own vocabulary, the same sequence was replayed through ModelRunner's thinking
/// parser and this application's terminal output and reproduced the screen exactly, and the same behaviour is
/// reported for the 9B, 27B, 35B-A3B and 122B-A10B variants on other runtimes (Transformers, EXL3, GGUF) in
/// https://huggingface.co/Qwen/Qwen3.5-27B/discussions/33 - where, at that position, ".c" was given a
/// probability of about 0.54 against about 0.46 for ".", so no sampling setting reliably avoids it. Qwen has
/// published no fix.
/// </para>
/// <para>
/// WHAT IT DOES. When the reasoning ends with ".cw" - optionally followed by whitespace - the "cw" is dropped
/// and the period (which belongs to the ".c" token) and the whitespace are kept, so "response.cw" becomes
/// "response.". Nothing else is touched: ".cw" anywhere else in the reasoning, and "cw" without the period in
/// front of it, are passed through unchanged, and the answer text never goes through this filter at all.
/// </para>
/// <para>
/// THIS IS A GUESS-BASED PATCH, KEPT DELIBERATELY NARROW. The same report shows the model sometimes writes
/// other fragments in that spot instead (".cs" and ".be" are quoted), and those are NOT removed here: a wider
/// filter would eat real text whenever the reasoning genuinely ends with such a fragment (a file name such as
/// "Program.cs", say). And in the unlikely case that the reasoning genuinely ends with ".cw", the "cw" is lost
/// - an accepted cost, since the reasoning is only shown, never kept or sent back to the model.
/// </para>
/// <para>
/// HOW IT STREAMS. The reasoning arrives in small pieces, so the filter cannot know that a trailing "." or ".c"
/// or ".cw" is the end of the reasoning until the reasoning is over. It therefore HOLDS BACK only a tail that
/// could still turn out to be the stray pair - at most a period, "c", "w" and some whitespace - and releases
/// everything before it at once. The held tail is released (with "cw" removed if it is the stray pair) by
/// <see cref="Finish"/>, which is called when the answer starts or the turn ends. The cost is that a sentence's
/// final period can appear a moment later than the word before it. If a turn is cancelled while a tail is
/// held, those few characters of reasoning are simply not shown.
/// </para>
/// <para>
/// One instance serves one stream of reasoning at a time and is not thread-safe.
/// </para>
/// </remarks>
internal sealed class ThinkingTailFilter
{
    /// <summary>The stray pair as it appears in text: the ".c" token followed by the "w" token.</summary>
    private const string StrayTail = ".cw";

    private string _held = "";

    /// <summary>Gets whether any reasoning text is being held back, waiting to see whether the reasoning ends.</summary>
    internal bool IsHolding => _held.Length > 0;

    /// <summary>
    /// Takes the next piece of reasoning and returns the part of it (together with anything held from before)
    /// that can be shown now. May return an empty string when the whole piece has to be held back.
    /// </summary>
    /// <param name="piece">The next piece of the reasoning, exactly as the model wrote it.</param>
    /// <returns>The text that can be shown now.</returns>
    internal string Push(string piece)
    {
        if (string.IsNullOrEmpty(piece))
        {
            return "";
        }

        string text = _held + piece;

        // Any tail that could still become the stray pair starts with a period, and it can only be the LAST
        // period: a tail containing a second period would not match.
        int start = text.LastIndexOf('.');
        if (start >= 0 && CouldBecomeStrayTail(text, start))
        {
            _held = text.Substring(start);
            return text.Substring(0, start);
        }

        _held = "";
        return text;
    }

    /// <summary>
    /// Ends the reasoning: returns whatever was held back, with the stray "cw" removed when the reasoning ended
    /// with it. The filter is then empty and can serve the next turn.
    /// </summary>
    /// <returns>The rest of the reasoning to show; empty when nothing was held.</returns>
    internal string Finish()
    {
        string held = _held;
        _held = "";

        if (IsStrayTail(held))
        {
            // Keep the period (it is part of the ".c" token, standing where the model meant a plain ".") and any
            // whitespace after the pair; drop only the "cw".
            return "." + held.Substring(StrayTail.Length);
        }

        return held;
    }

    /// <summary>Whether text[start..] is ".", ".c", or ".cw" followed only by whitespace.</summary>
    private static bool CouldBecomeStrayTail(string text, int start)
    {
        int length = text.Length - start;

        if (length <= StrayTail.Length)
        {
            return string.CompareOrdinal(text, start, StrayTail, 0, length) == 0;
        }

        return IsStrayTail(text.AsSpan(start));
    }

    /// <summary>Whether the text is exactly ".cw" followed only by whitespace (possibly none).</summary>
    private static bool IsStrayTail(ReadOnlySpan<char> text)
    {
        if (!text.StartsWith(StrayTail, StringComparison.Ordinal))
        {
            return false;
        }

        return text.Slice(StrayTail.Length).IsWhiteSpace();
    }
}
