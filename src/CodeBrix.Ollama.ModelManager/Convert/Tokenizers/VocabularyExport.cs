using System;
using System.Collections.Generic;
using System.IO;
using System.Threading;
using System.Threading.Tasks;

namespace CodeBrix.Ollama.ModelManager; //was previously: conversion/llama.py@b10221, gguf-py/gguf/vocab.py@b10221;

/// <summary>
/// Chooses which kind of tokenizer a llama-family checkpoint carries and reads it, in the order the inference
/// engine's own converter chooses.
/// </summary>
/// <remarks>
/// <para>
/// THE ORDER IS THE RULE, and it is decided by which files are present rather than by anything a configuration
/// says. A <c>tokenizer.model</c> makes the checkpoint a SentencePiece one, whatever else sits beside it. With
/// no <c>tokenizer.model</c>, a <c>tokenizer.json</c> decides, by what kind of model it holds: a byte-fallback
/// BPE - SentencePiece's segmentation saved by the tokenizers library - is the second road, and a byte-level
/// BPE - the GPT-2 and Llama 3 family - is the third. With neither file, the byte-level GPT-2 file set -
/// <c>vocab.json</c> and <c>merges.txt</c> - is the fourth. This version reads the first, the third and the
/// fourth, and refuses the second by name, as it refuses a <c>tokenizer.json</c> of any other kind.
/// </para>
/// <para>
/// A <c>tokenizer.json</c> beside <c>vocab.json</c> and <c>merges.txt</c> is read in their place, because the
/// engine's converter reads it first too: it loads the tokenizer through the publisher's library, which takes the
/// <c>tokenizer.json</c> when there is one, and it takes the merge table out of that file before it ever looks
/// for <c>merges.txt</c>.
/// </para>
/// <para>
/// One key is written BEFORE the road is chosen, so every export carries it from the same place:
/// <c>tokenizer.ggml.add_space_prefix</c>, from <c>tokenizer_config.json</c>'s <c>add_prefix_space</c>, and only
/// when the file says it.
/// </para>
/// <para>
/// WHAT IS DELIBERATELY NOT HERE. After the vocabulary is read, the engine's converter applies two rules keyed
/// off the vocabulary SIZE alone: a checkpoint of 32,016 tokens is given four fixed infilling token identifiers,
/// and one of 49,152 tokens is given a false <c>add_bos_token</c>. Neither is reproduced, for one reason: both
/// write keys whose POSITION among the others decides the bytes of the file, and the only checkpoints that
/// could show that position are model families too large to check in as a fixture. A checkpoint of either size
/// therefore converts to a file that is correct and loadable but is not byte-identical to the engine's, and
/// that is recorded here, in THIRD-PARTY-NOTICES and in the maintainer notes rather than guessed at.
/// </para>
/// </remarks>
internal static class VocabularyExport
{
    /// <summary>Reads whichever tokenizer a checkpoint carries.</summary>
    /// <param name="directory">The checkpoint directory.</param>
    /// <param name="config">The checkpoint's configuration.</param>
    /// <param name="tokenizerConfig">The parsed <c>tokenizer_config.json</c>, or <see langword="null"/>.</param>
    /// <param name="addedSpecialTokens">
    /// Token contents the caller says are added and special, or <see langword="null"/> for none. They are the
    /// byte-level routes' input; a SentencePiece checkpoint declares its own in files that are always read.
    /// </param>
    /// <param name="cancellationToken">A token that cancels the read.</param>
    /// <returns>The vocabulary to write.</returns>
    /// <exception cref="NotSupportedException">The checkpoint's tokenizer is one this version does not read.</exception>
    /// <exception cref="ArgumentException">
    /// <paramref name="addedSpecialTokens"/> was supplied for a checkpoint that declares its own.
    /// </exception>
    internal static async Task<TokenizerExport> LoadAsync(string directory, HuggingFaceConfig config,
        TokenizerConfig tokenizerConfig, IReadOnlyList<string> addedSpecialTokens,
        CancellationToken cancellationToken)
    {
        bool isSentencePiece = File.Exists(Path.Combine(directory, SentencePieceModel.FileName));
        RequireReadableTokenizerFiles(directory, isSentencePiece, addedSpecialTokens);
        if (isSentencePiece)
        {
            return await SentencePieceTokenizerExport
                .LoadAsync(directory, config, tokenizerConfig, cancellationToken).ConfigureAwait(false);
        }

        TokenizerJson tokenizer = await TokenizerJson.LoadAsync(directory, cancellationToken).ConfigureAwait(false);
        if (tokenizer != null)
        {
            RequireByteLevelBpe(tokenizer);
            return await TokenizerJsonBpeTokenizerExport
                .LoadAsync(directory, tokenizer, config, tokenizerConfig, addedSpecialTokens, cancellationToken)
                .ConfigureAwait(false);
        }

        return await Gpt2BpeTokenizerExport
            .LoadAsync(directory, config, tokenizerConfig, addedSpecialTokens, cancellationToken)
            .ConfigureAwait(false);
    }

    private static void RequireReadableTokenizerFiles(string directory, bool isSentencePiece,
        IReadOnlyList<string> addedSpecialTokens)
    {
        if (File.Exists(Path.Combine(directory, "tekken.json"))
            && !File.Exists(Path.Combine(directory, TokenizerJson.FileName)))
        {
            throw new NotSupportedException("The checkpoint ships a tekken.json, so its tokenizer is one this " +
                "version does not read. This version reads a SentencePiece tokenizer.model, a byte-level BPE " +
                "tokenizer.json and the GPT-2 byte-level file set.");
        }

        if (isSentencePiece && addedSpecialTokens != null && addedSpecialTokens.Count > 0)
        {
            throw new ArgumentException("ConvertOptions.AddedSpecialTokens was supplied for a checkpoint " +
                "whose tokenizer is a SentencePiece model. Such a checkpoint declares what its added " +
                "tokens are, in added_tokens.json and in tokenizer_config.json, and both are read - so " +
                "there is nothing here for a caller to supply.", "options");
        }
    }

    /// <summary>
    /// Refuses a <c>tokenizer.json</c> whose model is not a byte-level BPE, naming what it is instead.
    /// </summary>
    /// <param name="tokenizer">The parsed <c>tokenizer.json</c>.</param>
    /// <exception cref="NotSupportedException">The tokenizer is of a kind this version does not read.</exception>
    private static void RequireByteLevelBpe(TokenizerJson tokenizer)
    {
        if (!string.Equals(tokenizer.ModelType, "BPE", StringComparison.Ordinal))
        {
            string kind = tokenizer.ModelType == null ? "no model type" : "a " + tokenizer.ModelType + " model";
            throw new NotSupportedException("The checkpoint ships a tokenizer.json and no tokenizer.model, and " +
                "the tokenizer.json holds " + kind + ". This version reads a byte-level BPE tokenizer.json, a " +
                "SentencePiece tokenizer.model and the GPT-2 byte-level file set - vocab.json and merges.txt.");
        }

        if (tokenizer.ByteFallback == true)
        {
            // The engine's converter reads this kind by loading it with the publisher's tokenizer library and
            // reading what it needs off the loaded object; it is that library's wrapper, not a file reader.
            throw new NotSupportedException("The checkpoint ships a tokenizer.json and no tokenizer.model, and " +
                "the tokenizer.json holds a byte-fallback BPE - a SentencePiece tokenizer saved by the " +
                "tokenizers library. Reading that file needs the publisher's own tokenizer library, which a " +
                "conversion never runs. This version reads a byte-level BPE tokenizer.json, a SentencePiece " +
                "tokenizer.model and the GPT-2 byte-level file set - vocab.json and merges.txt.");
        }

        if (!string.Equals(tokenizer.DecoderType, "ByteLevel", StringComparison.Ordinal))
        {
            string decoder = tokenizer.DecoderType == null
                ? "no decoder"
                : "the decoder \"" + tokenizer.DecoderType + "\"";
            throw new NotSupportedException("The checkpoint's tokenizer.json holds a BPE model with " + decoder +
                ", so it is not a byte-level BPE. This version reads a byte-level BPE tokenizer.json, a " +
                "SentencePiece tokenizer.model and the GPT-2 byte-level file set - vocab.json and merges.txt.");
        }
    }
}
