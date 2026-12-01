using System;
using System.Collections.Generic;
using System.IO;
using System.Text;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;

namespace CodeBrix.Ollama.ModelManager; //was previously: gguf-py/gguf/vocab.py@b10221;

/// <summary>
/// A checkpoint's <c>tokenizer.json</c> - the Hugging Face tokenizers library's own serialization of a whole
/// tokenizer - read for what a conversion needs: what kind of model it is, its vocabulary and merge table, its
/// added tokens, and the normalizer, pre-tokenizer, post-processor and decoder that decide how it is used.
/// </summary>
/// <remarks>
/// <para>
/// This is a FILE READER and nothing more. It does not tokenize, and it does not judge whether the tokenizer is
/// one a conversion can carry - that is for the road that reads it. What it does decide is the shape of the
/// file: a vocabulary entry that is not an identifier, an added token without one, or a merge table in neither
/// of the two forms the library writes is a <see cref="CheckpointFormatException"/>, because no conversion
/// could mean anything by it.
/// </para>
/// <para>
/// THE MERGE TABLE comes in two forms. The older is a list of strings, each the two pieces separated by one
/// space; the newer, written since the tokenizers library learned to merge pieces that themselves hold a space,
/// is a list of two-string arrays. The engine's converter keeps the first as it stands and turns the second into
/// the first, writing each space INSIDE a piece as <c>U+0120</c> - the character a byte-level vocabulary uses
/// for the space byte - so that the one separating space stays unambiguous. That is what is done here.
/// </para>
/// </remarks>
internal sealed class TokenizerJson
{
    /// <summary>The file this class reads.</summary>
    internal const string FileName = "tokenizer.json";

    /// <summary>What a space inside a merge piece is written as.</summary>
    private const char EncodedSpace = (char)(' ' + 256);

    private TokenizerJson()
    {
    }

    /// <summary>The path the tokenizer was read from, for messages.</summary>
    internal string FilePath { get; private set; }

    /// <summary>The model's <c>type</c> - <c>BPE</c>, for example - or <see langword="null"/> when it has none.</summary>
    internal string ModelType { get; private set; }

    /// <summary>The model's <c>byte_fallback</c> flag, or <see langword="null"/> when the file does not say.</summary>
    internal bool? ByteFallback { get; private set; }

    /// <summary>The model's <c>ignore_merges</c> flag, or <see langword="null"/> when the file does not say.</summary>
    internal bool? IgnoreMerges { get; private set; }

    /// <summary>The decoder's <c>type</c>, or <see langword="null"/> when there is no decoder.</summary>
    internal string DecoderType { get; private set; }

    /// <summary>The normalizer, or <see langword="null"/> when the file has none.</summary>
    internal JsonElement? Normalizer { get; private set; }

    /// <summary>The pre-tokenizer, or <see langword="null"/> when the file has none.</summary>
    internal JsonElement? PreTokenizer { get; private set; }

    /// <summary>The post-processor, or <see langword="null"/> when the file has none.</summary>
    internal JsonElement? PostProcessor { get; private set; }

    /// <summary>The model's vocabulary: each token's text and its identifier.</summary>
    internal IReadOnlyDictionary<string, long> Vocabulary { get; private set; }

    /// <summary>
    /// The merge table in rank order, each entry the two pieces separated by one space; empty when the file
    /// carries none.
    /// </summary>
    internal IReadOnlyList<string> Merges { get; private set; }

    /// <summary>The added tokens in the order the file lists them, each with the identifier the file states.</summary>
    internal IReadOnlyList<KeyValuePair<long, AddedToken>> AddedTokens { get; private set; }

    /// <summary>Reads the <c>tokenizer.json</c> in a checkpoint directory, if there is one.</summary>
    /// <param name="directory">The checkpoint directory.</param>
    /// <param name="cancellationToken">A token that cancels the read.</param>
    /// <returns>The tokenizer, or <see langword="null"/> when the directory has no <c>tokenizer.json</c>.</returns>
    /// <exception cref="CheckpointFormatException">The file is not a tokenizer this class can read.</exception>
    internal static async Task<TokenizerJson> LoadAsync(string directory, CancellationToken cancellationToken)
    {
        string path = Path.Combine(directory, FileName);
        if (!File.Exists(path))
        {
            return null;
        }

        byte[] content = await File.ReadAllBytesAsync(path, cancellationToken).ConfigureAwait(false);
        return Parse(content, path);
    }

    /// <summary>Reads a tokenizer from the bytes of a <c>tokenizer.json</c>.</summary>
    /// <param name="content">The file's bytes.</param>
    /// <param name="path">The path, for messages.</param>
    /// <returns>The tokenizer.</returns>
    /// <exception cref="CheckpointFormatException">The file is not a tokenizer this class can read.</exception>
    internal static TokenizerJson Parse(byte[] content, string path)
    {
        var tokenizer = new TokenizerJson { FilePath = path };
        try
        {
            using (JsonDocument document = JsonDocument.Parse(content))
            {
                JsonElement root = document.RootElement;
                if (root.ValueKind != JsonValueKind.Object)
                {
                    throw new CheckpointFormatException("The file \"" + path + "\" is not a JSON object.");
                }

                // The three small components are kept, as copies that outlive the document; the model is read
                // where it lies, since it is nearly all of the file.
                tokenizer.Normalizer = ReadObject(root, "normalizer");
                tokenizer.PreTokenizer = ReadObject(root, "pre_tokenizer");
                tokenizer.PostProcessor = ReadObject(root, "post_processor");
                tokenizer.DecoderType = root.TryGetProperty("decoder", out JsonElement decoder)
                    ? ReadString(decoder, "type")
                    : null;
                tokenizer.AddedTokens = ReadAddedTokens(root, path);

                var vocabulary = new Dictionary<string, long>(StringComparer.Ordinal);
                var merges = new List<string>();
                if (root.TryGetProperty("model", out JsonElement model) && model.ValueKind == JsonValueKind.Object)
                {
                    tokenizer.ModelType = ReadString(model, "type");
                    tokenizer.ByteFallback = ReadBoolean(model, "byte_fallback");
                    tokenizer.IgnoreMerges = ReadBoolean(model, "ignore_merges");
                    ReadVocabulary(model, path, vocabulary);
                    ReadMerges(model, path, merges);
                }

                tokenizer.Vocabulary = vocabulary;
                tokenizer.Merges = merges;
            }
        }
        catch (JsonException exception)
        {
            throw new CheckpointFormatException("The file \"" + path + "\" is not valid JSON.", exception);
        }

        return tokenizer;
    }

    /// <summary>Describes a JSON value briefly and exactly, for a message that has to name it.</summary>
    /// <param name="element">The value.</param>
    /// <returns>Its JSON text, cut short when it is long.</returns>
    internal static string Describe(JsonElement element)
    {
        string text = element.GetRawText();
        return text.Length <= 400 ? text : text.Substring(0, 400) + "...";
    }

    /// <summary>Gets a string property of an object.</summary>
    /// <param name="element">The object.</param>
    /// <param name="name">The property.</param>
    /// <returns>The value, or <see langword="null"/> when it is absent or not a string.</returns>
    internal static string ReadString(JsonElement element, string name)
    {
        return element.ValueKind == JsonValueKind.Object
            && element.TryGetProperty(name, out JsonElement value)
            && value.ValueKind == JsonValueKind.String
                ? value.GetString()
                : null;
    }

    /// <summary>Gets a boolean property of an object.</summary>
    /// <param name="element">The object.</param>
    /// <param name="name">The property.</param>
    /// <returns>The value, or <see langword="null"/> when it is absent or not a boolean.</returns>
    internal static bool? ReadBoolean(JsonElement element, string name)
    {
        if (element.ValueKind != JsonValueKind.Object || !element.TryGetProperty(name, out JsonElement value))
        {
            return null;
        }

        switch (value.ValueKind)
        {
            case JsonValueKind.True:
                return true;
            case JsonValueKind.False:
                return false;
            default:
                return null;
        }
    }

    private static JsonElement? ReadObject(JsonElement root, string name)
    {
        // A JSON null is what the library writes for a component the tokenizer does not have.
        return root.TryGetProperty(name, out JsonElement value) && value.ValueKind == JsonValueKind.Object
            ? value.Clone()
            : null;
    }

    private static List<KeyValuePair<long, AddedToken>> ReadAddedTokens(JsonElement root, string path)
    {
        var added = new List<KeyValuePair<long, AddedToken>>();
        if (!root.TryGetProperty("added_tokens", out JsonElement list) || list.ValueKind != JsonValueKind.Array)
        {
            return added;
        }

        foreach (JsonElement entry in list.EnumerateArray())
        {
            string content = ReadString(entry, "content");
            if (content == null
                || !entry.TryGetProperty("id", out JsonElement idElement)
                || idElement.ValueKind != JsonValueKind.Number
                || !idElement.TryGetInt64(out long id)
                || id < 0)
            {
                throw new CheckpointFormatException("The file \"" + path + "\" lists an added token without a " +
                    "content and an identifier: " + Describe(entry) + ".");
            }

            bool special = ReadBoolean(entry, "special") == true;
            bool normalized = ReadBoolean(entry, "normalized") == true;
            added.Add(new KeyValuePair<long, AddedToken>(id, new AddedToken(content, special, normalized)));
        }

        return added;
    }

    private static void ReadVocabulary(JsonElement model, string path, Dictionary<string, long> vocabulary)
    {
        if (!model.TryGetProperty("vocab", out JsonElement vocab) || vocab.ValueKind != JsonValueKind.Object)
        {
            return;
        }

        foreach (JsonProperty property in vocab.EnumerateObject())
        {
            if (property.Value.ValueKind != JsonValueKind.Number
                || !property.Value.TryGetInt64(out long id)
                || id < 0)
            {
                throw new CheckpointFormatException("The file \"" + path + "\" maps the token \"" +
                    property.Name + "\" on to something that is not an identifier.");
            }

            vocabulary[property.Name] = id;
        }
    }

    private static void ReadMerges(JsonElement model, string path, List<string> merges)
    {
        if (!model.TryGetProperty("merges", out JsonElement list) || list.ValueKind != JsonValueKind.Array)
        {
            return;
        }

        bool sawString = false;
        bool sawPair = false;
        foreach (JsonElement merge in list.EnumerateArray())
        {
            if (merge.ValueKind == JsonValueKind.String)
            {
                // The older form, kept exactly as it is written.
                sawString = true;
                merges.Add(merge.GetString());
            }
            else if (merge.ValueKind == JsonValueKind.Array && merge.GetArrayLength() == 2
                && merge[0].ValueKind == JsonValueKind.String && merge[1].ValueKind == JsonValueKind.String)
            {
                sawPair = true;
                merges.Add(EncodeSpaces(merge[0].GetString()) + " " + EncodeSpaces(merge[1].GetString()));
            }
            else
            {
                throw new CheckpointFormatException("The file \"" + path + "\" holds the merge " +
                    Describe(merge) + ", which is neither of the two forms the tokenizers library writes - " +
                    "\"left right\", or [\"left\", \"right\"].");
            }

            if (sawString && sawPair)
            {
                // The engine's converter decides the form from the first entry and reads every other entry as
                // that form, so a table that mixes them would be read as something it does not say.
                throw new CheckpointFormatException("The file \"" + path + "\" mixes the two forms of merge in " +
                    "one table.");
            }
        }
    }

    private static string EncodeSpaces(string piece)
    {
        if (piece.IndexOf(' ') < 0)
        {
            return piece;
        }

        var encoded = new StringBuilder(piece.Length);
        foreach (char character in piece)
        {
            encoded.Append(character == ' ' ? EncodedSpace : character);
        }

        return encoded.ToString();
    }
}
