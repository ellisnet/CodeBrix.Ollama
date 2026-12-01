using System;
using System.Collections.Generic;
using System.IO;
using System.Threading;
using System.Threading.Tasks;

namespace CodeBrix.Ollama.ModelRunner; //was previously: OpenBMB/VoxCPM src/voxcpm/model/utils.py@300e426 (mask_multichar_chinese_tokens, L40-138);

/// <summary>
/// VoxCPM2's text tokenizer: the publisher's <c>LlamaTokenizerFast</c> (here <see cref="SentencePieceBpeTokenizer"/>
/// over the bundle's own <c>tokenizer.json</c> and <c>tokenizer_config.json</c>) wrapped the way
/// <c>mask_multichar_chinese_tokens</c> wraps it, then the audio-start token appended.
/// </summary>
/// <remarks>
/// <para>
/// THE RECIPE. The text is tokenized WITHOUT special tokens - no beginning-of-sequence <c>&lt;s&gt;</c>, which is
/// what training fed too. Every resulting token whose text, with every <c>▁</c> removed, is a vocabulary entry of
/// two or more characters all in U+4E00 to U+9FFF is replaced by its characters, one token each (the <c>▁</c> is
/// dropped); the set of such entries is built from the raw vocabulary strings, so an entry that itself contains
/// <c>▁</c> is never in it. The token texts then become numbers, an unknown one becoming 0
/// (<c>&lt;unk&gt;</c>). Their count is <c>L</c>, the length the generation limits are reckoned from; the
/// audio-start token, 101, is appended after <c>L</c> is taken.
/// </para>
/// <para>
/// The repository's <c>tokenization_voxcpm2.py</c> is NOT what this is: that file is for vLLM, adds the
/// beginning-of-sequence token and splits a wider set of CJK ranges. The runtime wrapper ported here is what the
/// model was trained with.
/// </para>
/// </remarks>
internal sealed class VoxCpm2TextTokenizer
{
    private const char CjkFirst = '\u4E00';
    private const char CjkLast = '\u9FFF';
    private const string SpaceSymbol = "\u2581";

    private readonly SentencePieceBpeTokenizer tokenizer;
    private readonly HashSet<string> multiCharacterCjk;
    private readonly int[] append;

    /// <summary>Wraps a tokenizer.</summary>
    /// <param name="tokenizer">The publisher's tokenizer.</param>
    /// <param name="appendTokenIds">The ids appended after the text: VoxCPM2's <c>[101]</c>.</param>
    internal VoxCpm2TextTokenizer(SentencePieceBpeTokenizer tokenizer, IReadOnlyList<int> appendTokenIds)
    {
        this.tokenizer = tokenizer ?? throw new ArgumentNullException(nameof(tokenizer));
        append = new int[appendTokenIds.Count];
        for (int i = 0; i < append.Length; i++) append[i] = appendTokenIds[i];

        multiCharacterCjk = new HashSet<string>(StringComparer.Ordinal);
        foreach (string entry in tokenizer.VocabularyStrings)
        {
            if (IsMultiCharacterCjk(entry)) multiCharacterCjk.Add(entry);
        }

        // transformers' tokenizer.vocab includes the added tokens; none of them is CJK, but they are looked at
        // for the same reason the vocabulary is.
        foreach (string entry in tokenizer.AddedContents)
        {
            if (IsMultiCharacterCjk(entry)) multiCharacterCjk.Add(entry);
        }
    }

    /// <summary>The underlying tokenizer.</summary>
    internal SentencePieceBpeTokenizer Inner => tokenizer;

    /// <summary>The number of multi-character CJK vocabulary entries that are split into characters.</summary>
    internal int MultiCharacterCjkCount => multiCharacterCjk.Count;

    /// <summary>Reads the tokenizer out of the bundle's two tokenizer files.</summary>
    /// <param name="tokenizerPath">The path of <c>tokenizer.json</c>.</param>
    /// <param name="configPath">The path of <c>tokenizer_config.json</c>.</param>
    /// <param name="appendTokenIds">The ids appended after the text.</param>
    /// <param name="cancellationToken">A token to cancel the read.</param>
    /// <returns>The tokenizer.</returns>
    /// <exception cref="ModelLoadException">A file is missing, or is not a tokenizer this library can read.</exception>
    internal static async Task<VoxCpm2TextTokenizer> LoadAsync(
        string tokenizerPath, string configPath, IReadOnlyList<int> appendTokenIds, CancellationToken cancellationToken)
    {
        string tokenizerJson = await ReadAsync(tokenizerPath, cancellationToken).ConfigureAwait(false);
        string configJson = await ReadAsync(configPath, cancellationToken).ConfigureAwait(false);
        return new VoxCpm2TextTokenizer(
            SentencePieceBpeTokenizer.Parse(tokenizerJson, configJson, tokenizerPath), appendTokenIds);
    }

    /// <summary>Tokenizes prepared text (see <see cref="VoxCpm2Prompt.Build"/>) into the prompt's ids.</summary>
    /// <param name="text">The prepared text.</param>
    /// <returns>The ids, the appended ones included, and <c>L</c>, the count before them.</returns>
    /// <exception cref="ArgumentException">The text holds an added token, which this library does not let text inject.</exception>
    internal VoxCpm2TokenizedText Encode(string text)
    {
        List<string> tokens = Tokens(text, out string control);
        if (control != null)
        {
            throw new ArgumentException(
                $"The text or voice description holds '{control}', which the VoxCPM2 tokenizer reads as one of its "
                + "control tokens rather than as text. Remove it.",
                nameof(text));
        }

        long[] ids = new long[tokens.Count + append.Length];
        for (int i = 0; i < tokens.Count; i++)
        {
            ids[i] = tokenizer.TryGetId(tokens[i], out int id) ? id : Math.Max(tokenizer.UnknownId, 0);
        }

        for (int i = 0; i < append.Length; i++) ids[tokens.Count + i] = append[i];
        return new VoxCpm2TokenizedText(ids, tokens.Count, tokens);
    }

    /// <summary>
    /// The token texts of <c>mask_multichar_chinese_tokens.tokenize</c>: the tokenizer's tokens with every
    /// multi-character CJK one split into characters.
    /// </summary>
    /// <param name="text">The prepared text.</param>
    /// <param name="control">The first added token the text holds, or <see langword="null"/> when it holds none.</param>
    /// <returns>The token texts.</returns>
    internal List<string> Tokens(string text, out string control)
    {
        control = null;
        List<string> result = new List<string>();

        foreach (SentencePieceBpeToken token in tokenizer.Tokenize(text))
        {
            if (token.IsAdded)
            {
                control ??= token.Text;
                result.Add(token.Text);
                continue;
            }

            string clean = token.Text.Replace(SpaceSymbol, string.Empty, StringComparison.Ordinal);
            if (multiCharacterCjk.Contains(clean))
            {
                // Every character of a set member is in U+4E00..U+9FFF, so one UTF-16 unit is one character.
                foreach (char character in clean) result.Add(character.ToString());
                continue;
            }

            result.Add(token.Text);
        }

        return result;
    }

    /// <summary>
    /// Whether a vocabulary entry is in the split set: <c>len(t) &gt;= 2 and all("一" &lt;= c &lt;= "鿿" for c in t)</c>.
    /// </summary>
    /// <param name="entry">The entry.</param>
    /// <returns>Whether it is.</returns>
    internal static bool IsMultiCharacterCjk(string entry)
    {
        if (entry.Length < 2) return false;
        foreach (char character in entry)
        {
            if (character < CjkFirst || character > CjkLast) return false;
        }

        return true;
    }

    private static async Task<string> ReadAsync(string path, CancellationToken cancellationToken)
    {
        if (string.IsNullOrWhiteSpace(path) || !File.Exists(path))
        {
            throw new ModelLoadException($"The VoxCPM2 tokenizer file '{path}' is not there.");
        }

        return await File.ReadAllTextAsync(path, cancellationToken).ConfigureAwait(false);
    }
}
