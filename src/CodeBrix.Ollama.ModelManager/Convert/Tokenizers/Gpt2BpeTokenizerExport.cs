using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;

namespace CodeBrix.Ollama.ModelManager; //was previously: conversion/base.py@b10221, gguf-py/gguf/vocab.py@b10221, conversion/base.py@b12891;

/// <summary>
/// Turns a GPT-2 byte-level BPE tokenizer - <c>vocab.json</c> plus <c>merges.txt</c> - into the vocabulary a
/// GGUF file carries.
/// </summary>
/// <remarks>
/// <para>
/// Four rules here are ported rather than invented, and each of them changes the bytes of the output. Every
/// identifier below the configured vocabulary size gets an entry, so a vocabulary shorter than the model's
/// embedding matrix is padded with <c>[PAD&lt;n&gt;]</c> placeholders of type unused. The vocabulary is
/// <c>vocab.json</c> PLUS the added tokens <c>tokenizer_config.json</c> lists under identifiers
/// <c>vocab.json</c> does not hold, because the tokenizer library the engine's converter loads the files with
/// adds them there - a Qwen checkpoint keeps every one of its special tokens only in that list. An entry the
/// publisher added by hand is a control token when it is marked special OR merely looks special (the
/// <c>&lt;|...|&gt;</c> shape, among others), and a user-defined token otherwise, and only an added entry can
/// be either - the rest of the vocabulary is normal. And the pre-tokenizer written into the file is the one the
/// tokenizer class implements: <c>qwen2</c> for the Qwen2 tokenizer class, <c>gpt-2</c> for every other.
/// </para>
/// <para>
/// THE PRE-TOKENIZER is the one rule that is not read the engine's way, because the engine's way cannot be taken
/// without running the publisher's tokenizer: its converter encodes a fixed test string, hashes the identifiers
/// that come back and looks the hash up in a table of known models. On this road nothing in the files declares a
/// splitting expression, but the tokenizer CLASS does: the class is what <c>tokenizer_config.json</c> tells the
/// tokenizer library to build, and the class fixes the split. The Qwen2 class splits digits one at a time, which
/// is the engine's <c>qwen2</c> pre-tokenizer - the name the engine's hash table gives every Qwen2-family
/// checkpoint - and every other class keeps the GPT-2 split this road has always written.
/// </para>
/// <para>
/// This version reads the file set the GPT-2 path uses: <c>vocab.json</c>, <c>merges.txt</c> and
/// <c>tokenizer_config.json</c>. A checkpoint that also ships <c>tokenizer.model</c> or <c>tokenizer.json</c>
/// takes a different road through the engine's converter and is refused here by name rather than converted
/// along this one.
/// </para>
/// </remarks>
internal static class Gpt2BpeTokenizerExport
{
    /// <summary>The tokenizer model name this export writes.</summary>
    internal const string TokenizerModel = "gpt2";

    /// <summary>The pre-tokenizer this export writes for every tokenizer class but the Qwen2 one.</summary>
    internal const string PreTokenizer = "gpt-2";

    /// <summary>The pre-tokenizer this export writes for the Qwen2 tokenizer class.</summary>
    internal const string Qwen2PreTokenizer = "qwen2";

    private const string SentencePieceSpace = "▁";

    /// <summary>
    /// The public parameter the supplied token names arrive through, which is what an
    /// <see cref="ArgumentException"/> about one of them has to name.
    /// </summary>
    private const string OptionsParameterName = "options";

    /// <summary>Reads a checkpoint's GPT-2 tokenizer files and builds the vocabulary to write.</summary>
    /// <param name="directory">The checkpoint directory.</param>
    /// <param name="config">The checkpoint's configuration, which supplies the vocabulary size.</param>
    /// <param name="tokenizerConfig">The parsed <c>tokenizer_config.json</c>, or <see langword="null"/>.</param>
    /// <param name="addedSpecialTokens">
    /// Token contents the caller says are added and special, or <see langword="null"/> for none.
    /// </param>
    /// <param name="cancellationToken">A token that cancels the read.</param>
    /// <returns>The vocabulary, the merges, the special tokens and the chat template.</returns>
    /// <exception cref="ArgumentException">
    /// <paramref name="addedSpecialTokens"/> names a token the vocabulary does not hold.
    /// </exception>
    internal static Task<TokenizerExport> LoadAsync(string directory, HuggingFaceConfig config,
        TokenizerConfig tokenizerConfig, IReadOnlyList<string> addedSpecialTokens,
        CancellationToken cancellationToken)
    {
        return LoadAsync(directory, config, tokenizerConfig, addedSpecialTokens, null, cancellationToken);
    }

    /// <summary>
    /// Reads a checkpoint's GPT-2 tokenizer files and builds the vocabulary to write, for a model whose
    /// vocabulary size is not the <c>vocab_size</c> at the top of its <c>config.json</c>.
    /// </summary>
    /// <param name="directory">The checkpoint directory.</param>
    /// <param name="config">The checkpoint's configuration, which supplies the special-token identifiers.</param>
    /// <param name="tokenizerConfig">The parsed <c>tokenizer_config.json</c>, or <see langword="null"/>.</param>
    /// <param name="addedSpecialTokens">
    /// Token contents the caller says are added and special, or <see langword="null"/> for none.
    /// </param>
    /// <param name="vocabularySize">
    /// The vocabulary size to pad up to, or <see langword="null"/> to read <c>vocab_size</c> from
    /// <paramref name="config"/>. A model whose text vocabulary is declared somewhere else - Qwen3-TTS keeps it in
    /// <c>talker_config.text_vocab_size</c> - passes it here, as the engine's converter does through the
    /// hyperparameters it hands this step.
    /// </param>
    /// <param name="cancellationToken">A token that cancels the read.</param>
    /// <returns>The vocabulary, the merges, the special tokens and the chat template.</returns>
    /// <exception cref="ArgumentException">
    /// <paramref name="addedSpecialTokens"/> names a token the vocabulary does not hold.
    /// </exception>
    internal static async Task<TokenizerExport> LoadAsync(string directory, HuggingFaceConfig config,
        TokenizerConfig tokenizerConfig, IReadOnlyList<string> addedSpecialTokens, long? vocabularySize,
        CancellationToken cancellationToken)
    {
        RequireGpt2FileSet(directory, tokenizerConfig);

        Dictionary<long, string> reverseVocabulary = await ReadVocabularyAsync(directory, cancellationToken)
            .ConfigureAwait(false);
        AddListedTokens(tokenizerConfig, reverseVocabulary);
        long size = GetVocabularySize(config, vocabularySize, reverseVocabulary);
        HashSet<string> supplied = ReadSuppliedTokens(addedSpecialTokens, reverseVocabulary);

        var export = new TokenizerExport
        {
            Model = TokenizerModel,
            Pre = ChoosePreTokenizer(tokenizerConfig),
            AddSpacePrefix = tokenizerConfig == null ? null : tokenizerConfig.AddPrefixSpace,
        };

        for (long id = 0; id < size; id++)
        {
            if (!reverseVocabulary.TryGetValue(id, out string token))
            {
                export.Tokens.Add("[PAD" + id.ToString(CultureInfo.InvariantCulture) + "]");
                export.TokenTypes.Add((int)GgufTokenType.Unused);
                continue;
            }

            export.TokenTypes.Add((int)ClassifyToken(tokenizerConfig, supplied, id, ref token));
            export.Tokens.Add(token);
        }

        SpecialVocabulary special = await SpecialVocabulary
            .LoadAsync(directory, tokenizerConfig, config, true, cancellationToken).ConfigureAwait(false);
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
    /// The pre-tokenizer the engine needs for a tokenizer class: <c>qwen2</c> for the Qwen2 class, in its slow
    /// or its fast form, and <c>gpt-2</c> for every other class and for no class at all.
    /// </summary>
    /// <param name="tokenizerConfig">The parsed <c>tokenizer_config.json</c>, or <see langword="null"/>.</param>
    /// <returns>The engine's pre-tokenizer name.</returns>
    internal static string ChoosePreTokenizer(TokenizerConfig tokenizerConfig)
    {
        string tokenizerClass = tokenizerConfig == null ? null : tokenizerConfig.TokenizerClass;
        if (string.Equals(tokenizerClass, "Qwen2Tokenizer", StringComparison.Ordinal)
            || string.Equals(tokenizerClass, "Qwen2TokenizerFast", StringComparison.Ordinal))
        {
            return Qwen2PreTokenizer;
        }

        return PreTokenizer;
    }

    /// <summary>
    /// Adds to the vocabulary every token <c>tokenizer_config.json</c> lists as added under an identifier that
    /// <c>vocab.json</c> does not hold.
    /// </summary>
    /// <param name="tokenizerConfig">The parsed <c>tokenizer_config.json</c>, or <see langword="null"/>.</param>
    /// <param name="reverseVocabulary">The vocabulary read from <c>vocab.json</c>, keyed by identifier.</param>
    /// <remarks>
    /// The tokenizer library builds its vocabulary out of both files, giving each added token the identifier its
    /// entry is listed under, and the engine's converter reads the vocabulary from that library. An identifier
    /// <c>vocab.json</c> already holds keeps what <c>vocab.json</c> says, which is what every checkpoint whose
    /// added tokens are also in <c>vocab.json</c> - the GPT-2 family's own - has always been converted to.
    /// </remarks>
    private static void AddListedTokens(TokenizerConfig tokenizerConfig, Dictionary<long, string> reverseVocabulary)
    {
        if (tokenizerConfig == null)
        {
            return;
        }

        foreach (KeyValuePair<long, AddedToken> entry in tokenizerConfig.AddedTokens)
        {
            if (entry.Key >= 0 && !reverseVocabulary.ContainsKey(entry.Key))
            {
                reverseVocabulary[entry.Key] = entry.Value.Content;
            }
        }
    }

    /// <summary>Whether a token's text looks like a control token even when nothing says it is one.</summary>
    /// <param name="token">The token's text.</param>
    /// <returns><see langword="true"/> when it looks special.</returns>
    internal static bool DoesTokenLookSpecial(string token)
    {
        if (string.Equals(token, "<pad>", StringComparison.Ordinal)
            || string.Equals(token, "<mask>", StringComparison.Ordinal)
            || string.Equals(token, "<2mass>", StringComparison.Ordinal)
            || string.Equals(token, "[@BOS@]", StringComparison.Ordinal))
        {
            return true;
        }

        if (token.StartsWith("<|", StringComparison.Ordinal) && token.EndsWith("|>", StringComparison.Ordinal))
        {
            return true;
        }

        if (token.StartsWith("<｜", StringComparison.Ordinal)
            && token.EndsWith("｜>", StringComparison.Ordinal))
        {
            return true;
        }

        return token.StartsWith("<unused", StringComparison.Ordinal)
            && token.EndsWith(">", StringComparison.Ordinal);
    }

    /// <summary>
    /// Checks the token contents the caller supplied against the vocabulary and collects them.
    /// </summary>
    /// <param name="named">The contents the caller named, or <see langword="null"/>.</param>
    /// <param name="reverseVocabulary">The vocabulary, keyed by identifier.</param>
    /// <returns>The contents, as a set; empty when the caller named none.</returns>
    /// <exception cref="ArgumentException">A named token is empty, or is not in the vocabulary.</exception>
    /// <remarks>Both byte-level roads take the caller's tokens through this one check.</remarks>
    internal static HashSet<string> ReadSuppliedTokens(IReadOnlyList<string> named,
        Dictionary<long, string> reverseVocabulary)
    {
        var supplied = new HashSet<string>(StringComparer.Ordinal);
        if (named == null || named.Count == 0)
        {
            return supplied;
        }

        var contents = new HashSet<string>(StringComparer.Ordinal);
        foreach (KeyValuePair<long, string> entry in reverseVocabulary)
        {
            contents.Add(entry.Value);
        }

        for (int i = 0; i < named.Count; i++)
        {
            string token = named[i];
            if (string.IsNullOrEmpty(token))
            {
                throw new ArgumentException("ConvertOptions.AddedSpecialTokens holds an empty entry at " +
                    "position " + i.ToString(CultureInfo.InvariantCulture) + ". Every entry names a token of " +
                    "the checkpoint's vocabulary.", OptionsParameterName);
            }

            if (!contents.Contains(token))
            {
                throw new ArgumentException("ConvertOptions.AddedSpecialTokens names the token \"" + token +
                    "\", which this checkpoint's vocabulary does not hold.", OptionsParameterName);
            }

            supplied.Add(token);
        }

        return supplied;
    }

    private static GgufTokenType ClassifyToken(TokenizerConfig tokenizerConfig, HashSet<string> supplied,
        long id, ref string token)
    {
        // A token the caller named is added and special by the caller's word, which is the one thing a
        // conversion that reads files cannot learn for itself. Everything after this line is the engine's
        // rule, applied to that answer exactly as it is applied to an answer read out of a file.
        bool added = supplied.Contains(token);
        bool special = added;
        if (!added && tokenizerConfig != null)
        {
            if (tokenizerConfig.AddedTokens.TryGetValue(id, out AddedToken entry)
                && string.Equals(entry.Content, token, StringComparison.Ordinal))
            {
                added = true;
                special = entry.Special;
            }
            else if (tokenizerConfig.IsDeclaredSpecialToken(token))
            {
                added = true;
                special = true;
            }
        }

        if (!added)
        {
            return GgufTokenType.Normal;
        }

        if (special || DoesTokenLookSpecial(token))
        {
            return GgufTokenType.Control;
        }

        token = token.Replace(SentencePieceSpace, " ");
        return GgufTokenType.UserDefined;
    }

    private static void RequireGpt2FileSet(string directory, TokenizerConfig tokenizerConfig)
    {
        if (File.Exists(Path.Combine(directory, "tokenizer.model")))
        {
            throw new NotSupportedException("The checkpoint ships a tokenizer.model, so its tokenizer is a " +
                "SentencePiece model. This version converts GPT-2 byte-level BPE tokenizers.");
        }

        if (File.Exists(Path.Combine(directory, "tokenizer.json")))
        {
            throw new NotSupportedException("The checkpoint ships a tokenizer.json. This version reads the " +
                "GPT-2 byte-level BPE file set - vocab.json and merges.txt - which is the set the checkpoints " +
                "it targets ship.");
        }

        if (!File.Exists(Path.Combine(directory, "vocab.json")))
        {
            string named = tokenizerConfig == null || tokenizerConfig.TokenizerClass == null
                ? "no tokenizer class"
                : "the tokenizer class \"" + tokenizerConfig.TokenizerClass + "\"";
            throw new NotSupportedException("The checkpoint has " + named + " and no vocab.json, so this " +
                "version cannot read its tokenizer.");
        }

        if (!File.Exists(Path.Combine(directory, "merges.txt")))
        {
            throw new NotSupportedException("The checkpoint has a vocab.json but no merges.txt, so its " +
                "tokenizer is not a GPT-2 byte-level BPE this version can convert.");
        }
    }

    private static async Task<Dictionary<long, string>> ReadVocabularyAsync(string directory,
        CancellationToken cancellationToken)
    {
        string path = Path.Combine(directory, "vocab.json");
        byte[] content = await File.ReadAllBytesAsync(path, cancellationToken).ConfigureAwait(false);
        var reverse = new Dictionary<long, string>();
        try
        {
            using (JsonDocument document = JsonDocument.Parse(content))
            {
                if (document.RootElement.ValueKind != JsonValueKind.Object)
                {
                    throw new CheckpointFormatException("The file \"" + path + "\" is not a JSON object.");
                }

                foreach (JsonProperty property in document.RootElement.EnumerateObject())
                {
                    if (property.Value.ValueKind != JsonValueKind.Number
                        || !property.Value.TryGetInt64(out long id))
                    {
                        throw new CheckpointFormatException("The file \"" + path + "\" maps the token \"" +
                            property.Name + "\" on to something that is not an identifier.");
                    }

                    reverse[id] = property.Name;
                }
            }
        }
        catch (JsonException exception)
        {
            throw new CheckpointFormatException("The file \"" + path + "\" is not valid JSON.", exception);
        }

        if (reverse.Count == 0)
        {
            throw new CheckpointFormatException("The file \"" + path + "\" holds no tokens.");
        }

        return reverse;
    }

    private static long GetVocabularySize(HuggingFaceConfig config, long? declared,
        Dictionary<long, string> reverseVocabulary)
    {
        long highest = -1;
        foreach (long id in reverseVocabulary.Keys)
        {
            if (id > highest)
            {
                highest = id;
            }
        }

        long size = declared.HasValue
            ? declared.Value
            : config.TryGetInt64(new[] { "vocab_size" }, out long configured)
                ? configured
                : reverseVocabulary.Count;
        if (highest >= size)
        {
            throw new CheckpointFormatException("The checkpoint's vocabulary holds the identifier " + highest +
                ", which is outside the vocabulary size " + size + " that config.json declares.");
        }

        return size;
    }
}
