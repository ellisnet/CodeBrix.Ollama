using System;
using System.Collections.Generic;
using System.Globalization;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;

namespace CodeBrix.Ollama.ModelManager; //was previously: conversion/base.py@b10221, gguf-py/gguf/vocab.py@b10221;

/// <summary>
/// Turns a byte-level BPE tokenizer held in a <c>tokenizer.json</c> - the GPT-2 and Llama 3 family, the form
/// most checkpoints published since 2024 ship and the only form many of them ship - into the vocabulary a GGUF
/// file carries.
/// </summary>
/// <remarks>
/// <para>
/// The engine's converter reads this file by LOADING it with the publisher's tokenizer library and asking the
/// loaded object for its vocabulary, its added tokens and an encoding of a test string. Everything but the last
/// is a reading of the file itself, and is done here from the file. The vocabulary is the model's own plus the
/// added tokens; an added token whose text the model's vocabulary already holds keeps the model's identifier
/// (that is how the tokenizer library resolves it), and is typed by its added-token flags all the same - CONTROL
/// when it is marked special or merely looks special, USER-DEFINED otherwise - while every other entry is
/// NORMAL. An identifier below the configured vocabulary size that nothing occupies is a <c>[PAD&lt;n&gt;]</c>
/// placeholder of type unused, exactly as on the <c>vocab.json</c> road. An added token the file lists under an
/// identifier the tokenizer library would not give it is refused rather than guessed at: the library ignores
/// the identifier the file states, so which row of the embedding matrix such a token was trained on cannot be
/// read from the files.
/// </para>
/// <para>
/// THE PRE-TOKENIZER is the one thing that is NOT read the engine's way, because the engine's way cannot be
/// taken without running the publisher's tokenizer: its converter encodes a fixed test string, hashes the
/// identifiers that come back and looks the hash up in a table of known models. This reads the pre-tokenizer
/// the file DECLARES instead - its splitting expression and its byte-level settings - and names it only when the
/// declaration is one whose behaviour in the engine is certain: the Llama 3 expression with byte-level
/// splitting off and <c>ignore_merges</c> set is <c>llama-bpe</c>, and plain byte-level splitting with the GPT-2
/// expression is <c>gpt-2</c>. Any other declaration, and any normalizer, is refused with a
/// <see cref="NotSupportedException"/> that names it. A name another table entry of the engine's would also
/// have produced - the same Llama 3 split is known under several model names there - is written as the one
/// these share, which the engine treats identically.
/// </para>
/// <para>
/// One step of the engine's is not taken, the same one the <c>vocab.json</c> road leaves out: an added token
/// the file marks as not normalized is encoded and decoded through the loaded tokenizer before it is typed. For
/// a token whose text is plain ASCII that round trip changes nothing, which covers every added token of the
/// checkpoints this road was written for.
/// </para>
/// </remarks>
internal static class TokenizerJsonBpeTokenizerExport
{
    /// <summary>The tokenizer model name this export writes.</summary>
    internal const string TokenizerModel = "gpt2";

    /// <summary>The engine's name for the Llama 3 pre-tokenizer.</summary>
    internal const string LlamaBpePreTokenizer = "llama-bpe";

    /// <summary>The engine's name for the GPT-2 pre-tokenizer.</summary>
    internal const string Gpt2PreTokenizer = "gpt-2";

    /// <summary>
    /// The splitting expression of the Llama 3 tokenizer, exactly as its <c>tokenizer.json</c> holds it.
    /// </summary>
    internal const string Llama3Pattern =
        @"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*" +
        @"|\s*[\r\n]+|\s+(?!\S)|\s+";

    private const string SentencePieceSpace = "▁";

    /// <summary>Reads a byte-level BPE <c>tokenizer.json</c> and builds the vocabulary to write.</summary>
    /// <param name="directory">The checkpoint directory.</param>
    /// <param name="tokenizer">The parsed <c>tokenizer.json</c>.</param>
    /// <param name="config">The checkpoint's configuration, which supplies the vocabulary size.</param>
    /// <param name="tokenizerConfig">The parsed <c>tokenizer_config.json</c>, or <see langword="null"/>.</param>
    /// <param name="addedSpecialTokens">
    /// Token contents the caller says are added and special, or <see langword="null"/> for none.
    /// </param>
    /// <param name="cancellationToken">A token that cancels the read.</param>
    /// <returns>The vocabulary, the merges, the special tokens and the chat template.</returns>
    /// <exception cref="NotSupportedException">The pre-tokenizer is not one this version can name.</exception>
    /// <exception cref="CheckpointFormatException">The tokenizer's vocabulary cannot be what the files say.</exception>
    /// <exception cref="ArgumentException">
    /// <paramref name="addedSpecialTokens"/> names a token the vocabulary does not hold.
    /// </exception>
    internal static async Task<TokenizerExport> LoadAsync(string directory, TokenizerJson tokenizer,
        HuggingFaceConfig config, TokenizerConfig tokenizerConfig, IReadOnlyList<string> addedSpecialTokens,
        CancellationToken cancellationToken)
    {
        if (tokenizer == null)
        {
            throw new ArgumentNullException(nameof(tokenizer));
        }

        string pre = IdentifyPreTokenizer(tokenizer);
        Dictionary<long, AddedToken> addedById = ResolveAddedTokens(tokenizer);
        Dictionary<long, string> reverseVocabulary = BuildReverseVocabulary(tokenizer, addedById);
        long vocabularySize = GetVocabularySize(config, reverseVocabulary, tokenizer.FilePath);
        HashSet<string> supplied = Gpt2BpeTokenizerExport.ReadSuppliedTokens(addedSpecialTokens, reverseVocabulary);

        var export = new TokenizerExport
        {
            Model = TokenizerModel,
            Pre = pre,
            AddSpacePrefix = tokenizerConfig == null ? null : tokenizerConfig.AddPrefixSpace,
        };

        for (long id = 0; id < vocabularySize; id++)
        {
            if (!reverseVocabulary.TryGetValue(id, out string token))
            {
                export.Tokens.Add("[PAD" + id.ToString(CultureInfo.InvariantCulture) + "]");
                export.TokenTypes.Add((int)GgufTokenType.Unused);
                continue;
            }

            export.TokenTypes.Add((int)ClassifyToken(tokenizerConfig, addedById, supplied, id, ref token));
            export.Tokens.Add(token);
        }

        SpecialVocabulary special = await SpecialVocabulary
            .LoadAsync(directory, tokenizerConfig, config, tokenizer, cancellationToken).ConfigureAwait(false);
        export.Merges.AddRange(special.Merges);
        foreach (KeyValuePair<string, long> entry in special.SpecialTokenIds)
        {
            export.SpecialTokenIds[entry.Key] = entry.Value;
        }

        foreach (KeyValuePair<string, bool> entry in special.AddSpecialTokens)
        {
            export.AddSpecialTokens[entry.Key] = entry.Value;
        }

        export.ChatTemplate = special.ChatTemplate;
        return export;
    }

    /// <summary>
    /// Names the engine's pre-tokenizer for what a <c>tokenizer.json</c> declares, or refuses it.
    /// </summary>
    /// <param name="tokenizer">The parsed <c>tokenizer.json</c>.</param>
    /// <returns><c>llama-bpe</c> or <c>gpt-2</c>.</returns>
    /// <exception cref="NotSupportedException">
    /// The declaration is not one this version can name with certainty; the message names it.
    /// </exception>
    internal static string IdentifyPreTokenizer(TokenizerJson tokenizer)
    {
        if (tokenizer.Normalizer.HasValue)
        {
            throw new NotSupportedException("The checkpoint's tokenizer.json normalizes text before splitting " +
                "it, with the normalizer " + TokenizerJson.Describe(tokenizer.Normalizer.Value) + ". The " +
                "inference engine's byte-level tokenizer does not normalize, so this version converts a " +
                "byte-level tokenizer.json only when it has no normalizer.");
        }

        if (!tokenizer.PreTokenizer.HasValue)
        {
            throw new NotSupportedException("The checkpoint's tokenizer.json declares no pre-tokenizer, so this " +
                "version cannot tell which of the inference engine's pre-tokenizers it needs.");
        }

        JsonElement pre = tokenizer.PreTokenizer.Value;
        string type = TokenizerJson.ReadString(pre, "type");
        if (string.Equals(type, "Sequence", StringComparison.Ordinal)
            && pre.TryGetProperty("pretokenizers", out JsonElement steps)
            && steps.ValueKind == JsonValueKind.Array
            && steps.GetArrayLength() == 2
            && IsIsolatingSplit(steps[0], out string pattern)
            && string.Equals(pattern, Llama3Pattern, StringComparison.Ordinal)
            && IsByteLevel(steps[1], false))
        {
            if (tokenizer.IgnoreMerges == true)
            {
                return LlamaBpePreTokenizer;
            }

            // The engine knows this split under more than one name, and the names differ in exactly this.
            throw new NotSupportedException("The checkpoint's tokenizer.json splits text with the Llama 3 " +
                "regular expression \"" + pattern + "\" but does not set ignore_merges, which the inference " +
                "engine's llama-bpe pre-tokenizer always does. The engine knows this split under other names " +
                "that differ in exactly that, and which one this checkpoint needs cannot be read from its files.");
        }

        if (string.Equals(type, "ByteLevel", StringComparison.Ordinal) && IsByteLevel(pre, true)
            && tokenizer.IgnoreMerges != true)
        {
            return Gpt2PreTokenizer;
        }

        string expression = FindPattern(pre);
        string named = expression != null
            ? "the regular expression \"" + expression + "\" (pre-tokenizer " + TokenizerJson.Describe(pre) + ")"
            : "the pre-tokenizer " + TokenizerJson.Describe(pre);
        throw new NotSupportedException("The checkpoint's tokenizer.json splits text with " + named +
            (tokenizer.IgnoreMerges == true ? " and sets ignore_merges" : string.Empty) + ", which this version " +
            "cannot match with certainty to a pre-tokenizer of the inference engine's. This version recognises " +
            "the Llama 3 split (written as llama-bpe) and the GPT-2 byte-level split (written as gpt-2).");
    }

    /// <summary>
    /// The added tokens keyed by the identifier the tokenizer library gives them, which must be the identifier
    /// the file states.
    /// </summary>
    private static Dictionary<long, AddedToken> ResolveAddedTokens(TokenizerJson tokenizer)
    {
        var byId = new Dictionary<long, AddedToken>();
        var byContent = new Dictionary<string, long>(StringComparer.Ordinal);
        long modelSize = tokenizer.Vocabulary.Count;
        long highest = -1;
        IReadOnlyList<KeyValuePair<long, AddedToken>> added = tokenizer.AddedTokens;
        for (int i = 0; i < added.Count; i++)
        {
            long stated = added[i].Key;
            AddedToken token = added[i].Value;
            if (token.Content.Length == 0)
            {
                // The tokenizer library skips an added token with no text.
                continue;
            }

            // The library looks the text up among the tokens it has already added, then in the model's own
            // vocabulary, and only then gives it the next identifier after both.
            long resolved;
            if (!byContent.TryGetValue(token.Content, out resolved)
                && !tokenizer.Vocabulary.TryGetValue(token.Content, out resolved))
            {
                resolved = highest >= modelSize || modelSize == 0 ? highest + 1 : modelSize;
            }

            if (resolved != stated)
            {
                throw new CheckpointFormatException("The file \"" + tokenizer.FilePath + "\" lists the added " +
                    "token \"" + token.Content + "\" under the identifier " +
                    stated.ToString(CultureInfo.InvariantCulture) + ", but the tokenizer it describes gives that " +
                    "token the identifier " + resolved.ToString(CultureInfo.InvariantCulture) + ", so which row " +
                    "of the model it is cannot be decided from the files.");
            }

            byContent[token.Content] = resolved;
            byId[resolved] = token;
            highest = Math.Max(highest, resolved);
        }

        return byId;
    }

    private static Dictionary<long, string> BuildReverseVocabulary(TokenizerJson tokenizer,
        Dictionary<long, AddedToken> addedById)
    {
        var reverse = new Dictionary<long, string>();
        foreach (KeyValuePair<string, long> entry in tokenizer.Vocabulary)
        {
            reverse[entry.Value] = entry.Key;
        }

        foreach (KeyValuePair<long, AddedToken> entry in addedById)
        {
            reverse[entry.Key] = entry.Value.Content;
        }

        if (reverse.Count == 0)
        {
            throw new CheckpointFormatException("The file \"" + tokenizer.FilePath + "\" holds no tokens.");
        }

        return reverse;
    }

    private static long GetVocabularySize(HuggingFaceConfig config, Dictionary<long, string> reverseVocabulary,
        string path)
    {
        long highest = -1;
        foreach (long id in reverseVocabulary.Keys)
        {
            highest = Math.Max(highest, id);
        }

        long size = config.TryGetInt64(new[] { "vocab_size" }, out long configured)
            ? configured
            : reverseVocabulary.Count;
        if (highest >= size)
        {
            throw new CheckpointFormatException("The checkpoint's vocabulary in \"" + path + "\" holds the " +
                "identifier " + highest + ", which is outside the vocabulary size " + size + " that config.json " +
                "declares.");
        }

        return size;
    }

    private static GgufTokenType ClassifyToken(TokenizerConfig tokenizerConfig,
        Dictionary<long, AddedToken> addedById, HashSet<string> supplied, long id, ref string token)
    {
        // The caller's word first, as on the vocab.json road. Then the tokenizer configuration's added-token
        // table, whose flags the loaded tokenizer adopts when they differ from the tokenizer file's; then the
        // tokenizer file's own added tokens; then a special token the configuration names, which the loaded
        // tokenizer adds as special when the files have not already added it.
        bool added = supplied.Contains(token);
        bool special = added;
        if (!added)
        {
            if (tokenizerConfig != null && tokenizerConfig.AddedTokens.TryGetValue(id, out AddedToken entry)
                && string.Equals(entry.Content, token, StringComparison.Ordinal))
            {
                added = true;
                special = entry.Special;
            }
            else if (addedById.TryGetValue(id, out AddedToken fromFile)
                && string.Equals(fromFile.Content, token, StringComparison.Ordinal))
            {
                added = true;
                special = fromFile.Special;
            }
            else if (tokenizerConfig != null && tokenizerConfig.IsDeclaredSpecialToken(token))
            {
                added = true;
                special = true;
            }
        }

        if (!added)
        {
            return GgufTokenType.Normal;
        }

        if (special || Gpt2BpeTokenizerExport.DoesTokenLookSpecial(token))
        {
            return GgufTokenType.Control;
        }

        token = token.Replace(SentencePieceSpace, " ");
        return GgufTokenType.UserDefined;
    }

    /// <summary>Whether a pre-tokenizer step splits on a regular expression and keeps each match on its own.</summary>
    private static bool IsIsolatingSplit(JsonElement step, out string pattern)
    {
        pattern = null;
        if (!string.Equals(TokenizerJson.ReadString(step, "type"), "Split", StringComparison.Ordinal)
            || !step.TryGetProperty("pattern", out JsonElement source))
        {
            return false;
        }

        pattern = TokenizerJson.ReadString(source, "Regex");
        return pattern != null
            && string.Equals(TokenizerJson.ReadString(step, "behavior"), "Isolated", StringComparison.Ordinal)
            && TokenizerJson.ReadBoolean(step, "invert") != true;
    }

    /// <summary>
    /// Whether a pre-tokenizer step is byte-level with no space put in front of the text, splitting with the
    /// GPT-2 expression of its own or not.
    /// </summary>
    private static bool IsByteLevel(JsonElement step, bool splitsWithItsOwnExpression)
    {
        if (!string.Equals(TokenizerJson.ReadString(step, "type"), "ByteLevel", StringComparison.Ordinal)
            || TokenizerJson.ReadBoolean(step, "add_prefix_space") != false)
        {
            return false;
        }

        // The tokenizers library defaults use_regex to true when the file leaves it out.
        bool useRegex = TokenizerJson.ReadBoolean(step, "use_regex") != false;
        return useRegex == splitsWithItsOwnExpression;
    }

    /// <summary>The first splitting expression a pre-tokenizer declares, wherever it sits, for a message.</summary>
    private static string FindPattern(JsonElement element)
    {
        if (element.ValueKind == JsonValueKind.Object)
        {
            if (element.TryGetProperty("pattern", out JsonElement source))
            {
                string pattern = TokenizerJson.ReadString(source, "Regex");
                if (pattern != null)
                {
                    return pattern;
                }
            }

            foreach (JsonProperty property in element.EnumerateObject())
            {
                string found = FindPattern(property.Value);
                if (found != null)
                {
                    return found;
                }
            }
        }
        else if (element.ValueKind == JsonValueKind.Array)
        {
            foreach (JsonElement item in element.EnumerateArray())
            {
                string found = FindPattern(item);
                if (found != null)
                {
                    return found;
                }
            }
        }

        return null;
    }
}
