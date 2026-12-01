using System;
using System.Collections.Generic;
using System.Globalization;
using System.Text;
using System.Text.Json;

namespace CodeBrix.Ollama.ModelRunner;

/// <summary>
/// A SentencePiece-style byte-pair encoder read out of a Hugging Face <c>tokenizer.json</c> - the kind a Llama
/// or MiniCPM tokenizer is saved as: a BPE model over Unicode characters with byte fallback, a normalizer that
/// turns spaces into <c>▁</c>, and no pre-tokenizer - turning text into token strings and numbers with nothing
/// installed.
/// </summary>
/// <remarks>
/// <para>
/// WHAT IT DOES, in the order the publisher's runtime (Hugging Face <c>tokenizers</c>, through transformers'
/// <c>LlamaTokenizerFast.tokenize</c>, which adds no special tokens) does it:
/// </para>
/// <list type="number">
/// <item>The added tokens are found in the raw text, matched literally, leftmost first and longest first at the
/// same place, and cut out; each is a token of its own. They come from <c>tokenizer.json</c>'s
/// <c>added_tokens</c> and from <c>tokenizer_config.json</c>'s <c>added_tokens_decoder</c>, which transformers
/// registers as well.</item>
/// <item>Each remaining piece of text is normalized on its own: for this kind of file, <c>Prepend("▁")</c>
/// (only when the piece is not empty) and then <c>Replace(" ", "▁")</c>.</item>
/// <item>There is no pre-tokenizer, so the whole normalized piece is ONE word for the byte-pair encoder. It is
/// split into Unicode characters (code points, not UTF-16 units). A character in the vocabulary is that token;
/// one that is not becomes its UTF-8 bytes as the tokens <c>&lt;0xXX&gt;</c> (byte fallback), and only when a
/// byte has no such token does it become the unknown token, consecutive unknowns fused into one.</item>
/// <item>The merges are applied the way <c>tokenizers</c>' <c>Word::merge_all</c> applies them: repeatedly, the
/// adjacent pair with the LOWEST merge rank, and of equal ranks the LEFTMOST, is merged into the token the merge
/// names, until no adjacent pair has a merge. This is not the same as merging every occurrence of the best pair
/// at once (the GPT-2 reference's way) when a merge uses a token that a higher-ranked merge creates, which this
/// kind of file has thousands of.</item>
/// </list>
/// <para>
/// WHAT IT REFUSES, at construction, with <see cref="ModelLoadException"/>: a model that is not BPE, BPE
/// dropout, a continuing-subword prefix or end-of-word suffix, a pre-tokenizer, a normalizer other than
/// <c>Prepend</c>, <c>Replace</c> with a string pattern, or a <c>Sequence</c> of those, an added token that is
/// normalized or strips or matches single words only, and a merge whose pieces or result are not in the
/// vocabulary (which <c>tokenizers</c> refuses as well). Those are features this reader does not implement, and
/// a file that uses them would be tokenized wrongly rather than refused if they were ignored.
/// </para>
/// <para>
/// It does not decode, and it adds no beginning-of-sequence token: the caller adds whatever ids its model
/// frames a prompt with.
/// </para>
/// </remarks>
internal sealed class SentencePieceBpeTokenizer
{
    private readonly Dictionary<string, int> vocabulary;
    private readonly Dictionary<int, string> spellings;
    private readonly Dictionary<long, Merge> merges;
    private readonly AddedToken[] added;
    private readonly Dictionary<string, AddedToken> addedByContent;
    private readonly Normalization[] normalizers;
    private readonly int[] byteTokens;
    private readonly bool byteFallback;
    private readonly bool fuseUnknown;
    private readonly bool ignoreMerges;
    private readonly int unknown;

    private SentencePieceBpeTokenizer(
        Dictionary<string, int> vocabulary,
        Dictionary<long, Merge> merges,
        int mergeCount,
        List<AddedToken> added,
        Normalization[] normalizers,
        bool byteFallback,
        bool fuseUnknown,
        bool ignoreMerges,
        int unknown)
    {
        this.vocabulary = vocabulary;
        this.merges = merges;
        this.normalizers = normalizers;
        this.byteFallback = byteFallback;
        this.fuseUnknown = fuseUnknown;
        this.ignoreMerges = ignoreMerges;
        this.unknown = unknown;

        spellings = new Dictionary<int, string>(vocabulary.Count + added.Count);
        foreach (KeyValuePair<string, int> entry in vocabulary) spellings.TryAdd(entry.Value, entry.Key);

        addedByContent = new Dictionary<string, AddedToken>(StringComparer.Ordinal);
        foreach (AddedToken token in added)
        {
            addedByContent.TryAdd(token.Content, token);
            spellings.TryAdd(token.Id, token.Content);
        }

        List<AddedToken> byLength = new List<AddedToken>(addedByContent.Values);
        byLength.Sort((left, right) =>
        {
            int byLengthDescending = right.Content.Length.CompareTo(left.Content.Length);
            return byLengthDescending != 0 ? byLengthDescending : string.CompareOrdinal(left.Content, right.Content);
        });
        this.added = byLength.ToArray();

        byteTokens = new int[256];
        for (int value = 0; value < 256; value++)
        {
            byteTokens[value] = vocabulary.TryGetValue(ByteToken((byte)value), out int id) ? id : -1;
        }

        MergeCount = mergeCount;
        int highest = -1;
        foreach (int id in spellings.Keys) highest = Math.Max(highest, id);
        Size = highest + 1;
    }

    /// <summary>The number of entries in the model's own vocabulary (<c>model.vocab</c>), not counting added tokens.</summary>
    internal int VocabularyCount => vocabulary.Count;

    /// <summary>The number of distinct added tokens (by content).</summary>
    internal int AddedCount => addedByContent.Count;

    /// <summary>The number of merges the file lists.</summary>
    internal int MergeCount { get; }

    /// <summary>One more than the highest token number in the vocabulary or among the added tokens.</summary>
    internal int Size { get; }

    /// <summary>The unknown token's number, or -1 when the file names none.</summary>
    internal int UnknownId => unknown;

    /// <summary>The spellings of the model's own vocabulary, for a caller that builds a set out of them.</summary>
    internal IEnumerable<string> VocabularyStrings => vocabulary.Keys;

    /// <summary>The added tokens' contents.</summary>
    internal IEnumerable<string> AddedContents => addedByContent.Keys;

    /// <summary>Reads the tokenizer out of the text of its files.</summary>
    /// <param name="tokenizerJson">The text of <c>tokenizer.json</c>.</param>
    /// <param name="tokenizerConfigJson">
    /// The text of <c>tokenizer_config.json</c>, whose <c>added_tokens_decoder</c> adds tokens of its own, or
    /// <see langword="null"/> for none.
    /// </param>
    /// <param name="source">Where the files came from, for messages.</param>
    /// <returns>The tokenizer.</returns>
    /// <exception cref="ModelLoadException">The files are not JSON, or describe something this reader does not implement.</exception>
    internal static SentencePieceBpeTokenizer Parse(string tokenizerJson, string tokenizerConfigJson, string source)
    {
        if (tokenizerJson == null) throw new ArgumentNullException(nameof(tokenizerJson));

        JsonDocument document = ParseJson(tokenizerJson, source + " (tokenizer.json)");
        JsonDocument config = tokenizerConfigJson == null ? null : ParseJson(tokenizerConfigJson, source + " (tokenizer_config.json)");

        using (document)
        using (config)
        {
            JsonElement root = document.RootElement;
            if (root.ValueKind != JsonValueKind.Object) throw Refuse(source, "tokenizer.json is not a JSON object");

            if (root.TryGetProperty("pre_tokenizer", out JsonElement preTokenizer) && preTokenizer.ValueKind != JsonValueKind.Null)
            {
                throw Refuse(source, "it has a pre-tokenizer, and this reader implements the SentencePiece-style files that have none");
            }

            Normalization[] normalizers = ReadNormalizers(root, source);

            if (!root.TryGetProperty("model", out JsonElement model) || model.ValueKind != JsonValueKind.Object)
            {
                throw Refuse(source, "it has no 'model' object");
            }

            string type = OptionalString(model, "type");
            if (!string.Equals(type, "BPE", StringComparison.Ordinal))
            {
                throw Refuse(source, $"its model is '{type ?? "(none)"}', not BPE");
            }

            if (model.TryGetProperty("dropout", out JsonElement dropout) && dropout.ValueKind != JsonValueKind.Null)
            {
                throw Refuse(source, "it asks for BPE dropout, which is a training-time feature this reader does not implement");
            }

            if (!string.IsNullOrEmpty(OptionalString(model, "continuing_subword_prefix"))
                || !string.IsNullOrEmpty(OptionalString(model, "end_of_word_suffix")))
            {
                throw Refuse(source, "it uses a continuing-subword prefix or an end-of-word suffix, which this reader does not implement");
            }

            bool byteFallback = OptionalBool(model, "byte_fallback", source);
            bool fuseUnknown = OptionalBool(model, "fuse_unk", source);
            bool ignoreMerges = OptionalBool(model, "ignore_merges", source);

            Dictionary<string, int> vocabulary = ReadVocabulary(model, source);
            (Dictionary<long, Merge> merges, int mergeCount) = ReadMerges(model, vocabulary, source);

            int unknown = -1;
            string unknownToken = OptionalString(model, "unk_token");
            if (unknownToken != null && !vocabulary.TryGetValue(unknownToken, out unknown))
            {
                throw Refuse(source, $"its unknown token '{unknownToken}' is not in the vocabulary");
            }

            List<AddedToken> added = new List<AddedToken>();
            if (root.TryGetProperty("added_tokens", out JsonElement addedTokens) && addedTokens.ValueKind == JsonValueKind.Array)
            {
                foreach (JsonElement entry in addedTokens.EnumerateArray())
                {
                    added.Add(ReadAddedToken(entry, ReadId(entry, "id", source), source));
                }
            }

            if (config != null && config.RootElement.ValueKind == JsonValueKind.Object
                && config.RootElement.TryGetProperty("added_tokens_decoder", out JsonElement decoder)
                && decoder.ValueKind == JsonValueKind.Object)
            {
                //transformers registers these beside the ones tokenizer.json lists; a content tokenizer.json
                //already has keeps tokenizer.json's number.
                foreach (JsonProperty entry in decoder.EnumerateObject())
                {
                    if (!int.TryParse(entry.Name, NumberStyles.None, CultureInfo.InvariantCulture, out int id))
                    {
                        throw Refuse(source, $"tokenizer_config.json's added_tokens_decoder has the key '{entry.Name}', which is not a token number");
                    }

                    added.Add(ReadAddedToken(entry.Value, id, source));
                }
            }

            return new SentencePieceBpeTokenizer(
                vocabulary, merges, mergeCount, added, normalizers, byteFallback, fuseUnknown, ignoreMerges, unknown);
        }
    }

    /// <summary>The token number for a token's text: the vocabulary's, else an added token's.</summary>
    /// <param name="text">The token's text.</param>
    /// <param name="id">The number, when there is one.</param>
    /// <returns>Whether there is one.</returns>
    internal bool TryGetId(string text, out int id)
    {
        if (vocabulary.TryGetValue(text, out id)) return true;
        if (addedByContent.TryGetValue(text, out AddedToken token))
        {
            id = token.Id;
            return true;
        }

        id = -1;
        return false;
    }

    /// <summary>Whether a token's text is one of the added tokens, and whether that one is special.</summary>
    /// <param name="text">The token's text.</param>
    /// <param name="isSpecial">Whether it is special, when it is an added token.</param>
    /// <returns>Whether it is an added token.</returns>
    internal bool IsAdded(string text, out bool isSpecial)
    {
        if (addedByContent.TryGetValue(text, out AddedToken token))
        {
            isSpecial = token.IsSpecial;
            return true;
        }

        isSpecial = false;
        return false;
    }

    /// <summary>Turns text into tokens, adding no special tokens of its own.</summary>
    /// <param name="text">The text.</param>
    /// <returns>The tokens, in order.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="text"/> is <see langword="null"/>.</exception>
    internal List<SentencePieceBpeToken> Tokenize(string text)
    {
        if (text == null) throw new ArgumentNullException(nameof(text));

        List<SentencePieceBpeToken> tokens = new List<SentencePieceBpeToken>();
        int plain = 0;
        int at = 0;
        while (at < text.Length)
        {
            AddedToken match = MatchAdded(text, at);
            if (match == null)
            {
                at++;
                continue;
            }

            if (at > plain) EncodeSegment(text.Substring(plain, at - plain), tokens);
            tokens.Add(new SentencePieceBpeToken(match.Content, match.Id, true, match.IsSpecial));
            at += match.Content.Length;
            plain = at;
        }

        if (plain < text.Length) EncodeSegment(text.Substring(plain), tokens);
        return tokens;
    }

    /// <summary>The byte-fallback token's text for one byte: <c>&lt;0x</c>, two upper-case hex digits, <c>&gt;</c>.</summary>
    /// <param name="value">The byte.</param>
    /// <returns>The text.</returns>
    internal static string ByteToken(byte value) => "<0x" + value.ToString("X2", CultureInfo.InvariantCulture) + ">";

    private AddedToken MatchAdded(string text, int at)
    {
        foreach (AddedToken token in added)
        {
            string content = token.Content;
            if (at + content.Length > text.Length) continue;
            if (string.CompareOrdinal(text, at, content, 0, content.Length) == 0) return token;
        }

        return null;
    }

    private void EncodeSegment(string segment, List<SentencePieceBpeToken> tokens)
    {
        string normalized = segment;
        foreach (Normalization step in normalizers) normalized = step.Apply(normalized);
        if (normalized.Length == 0) return;

        if (ignoreMerges && vocabulary.TryGetValue(normalized, out int whole))
        {
            tokens.Add(new SentencePieceBpeToken(normalized, whole, false, false));
            return;
        }

        foreach (int id in MergeWord(normalized))
        {
            tokens.Add(new SentencePieceBpeToken(spellings[id], id, false, false));
        }
    }

    /// <summary>
    /// One word through the byte-pair encoder, as <c>tokenizers</c>' <c>BPE::merge_word</c> and
    /// <c>Word::merge_all</c> do it: characters to tokens with byte fallback, then a queue of the adjacent pairs
    /// ordered by merge rank and then by position, merging the first one that is still a pair of neighbours.
    /// </summary>
    private List<int> MergeWord(string word)
    {
        List<int> symbols = new List<int>(word.Length);
        int pendingUnknown = 0;

        foreach (Rune rune in word.EnumerateRunes())
        {
            string character = rune.ToString();
            if (vocabulary.TryGetValue(character, out int id))
            {
                if (pendingUnknown > 0)
                {
                    symbols.Add(unknown);
                    pendingUnknown = 0;
                }

                symbols.Add(id);
                continue;
            }

            if (byteFallback && TryBytes(rune, symbols)) continue;

            if (unknown < 0) continue; // no unknown token: tokenizers drops the character.
            if (pendingUnknown > 0 && !fuseUnknown) symbols.Add(unknown);
            pendingUnknown++;
        }

        if (pendingUnknown > 0) symbols.Add(unknown);
        if (symbols.Count < 2 || merges.Count == 0) return symbols;

        int count = symbols.Count;
        int[] value = symbols.ToArray();
        int[] previous = new int[count];
        int[] next = new int[count];
        bool[] removed = new bool[count];
        for (int i = 0; i < count; i++)
        {
            previous[i] = i - 1;
            next[i] = i + 1 < count ? i + 1 : -1;
        }

        PriorityQueue<(int Position, int Result), long> queue = new PriorityQueue<(int, int), long>(count);
        for (int i = 0; i + 1 < count; i++)
        {
            if (merges.TryGetValue(Key(value[i], value[i + 1]), out Merge merge))
            {
                queue.Enqueue((i, merge.Result), Priority(merge.Rank, i));
            }
        }

        while (queue.TryDequeue(out (int Position, int Result) top, out _))
        {
            int position = top.Position;
            if (removed[position]) continue;

            int right = next[position];
            if (right < 0) continue;

            //An entry whose pair has changed since it was queued is stale: the pair at this position must still
            //merge into the same token.
            if (!merges.TryGetValue(Key(value[position], value[right]), out Merge current) || current.Result != top.Result)
            {
                continue;
            }

            value[position] = top.Result;
            removed[right] = true;
            next[position] = next[right];
            if (next[right] >= 0) previous[next[right]] = position;

            int left = previous[position];
            if (left >= 0 && merges.TryGetValue(Key(value[left], value[position]), out Merge withLeft))
            {
                queue.Enqueue((left, withLeft.Result), Priority(withLeft.Rank, left));
            }

            int after = next[position];
            if (after >= 0 && merges.TryGetValue(Key(value[position], value[after]), out Merge withRight))
            {
                queue.Enqueue((position, withRight.Result), Priority(withRight.Rank, position));
            }
        }

        List<int> result = new List<int>(count);
        for (int i = 0; i < count; i++)
        {
            if (!removed[i]) result.Add(value[i]);
        }

        return result;
    }

    private bool TryBytes(Rune rune, List<int> symbols)
    {
        Span<byte> utf8 = stackalloc byte[4];
        int length = rune.EncodeToUtf8(utf8);
        for (int i = 0; i < length; i++)
        {
            if (byteTokens[utf8[i]] < 0) return false;
        }

        for (int i = 0; i < length; i++) symbols.Add(byteTokens[utf8[i]]);
        return true;
    }

    private static long Key(int left, int right) => ((long)left << 32) | (uint)right;

    private static long Priority(int rank, int position) => ((long)rank << 32) | (uint)position;

    private static JsonDocument ParseJson(string json, string source)
    {
        try
        {
            return JsonDocument.Parse(json);
        }
        catch (JsonException exception)
        {
            throw new ModelLoadException($"'{source}' is not JSON: {exception.Message}", exception);
        }
    }

    private static Normalization[] ReadNormalizers(JsonElement root, string source)
    {
        List<Normalization> steps = new List<Normalization>();
        if (root.TryGetProperty("normalizer", out JsonElement normalizer) && normalizer.ValueKind != JsonValueKind.Null)
        {
            AddNormalizer(normalizer, steps, source);
        }

        return steps.ToArray();
    }

    private static void AddNormalizer(JsonElement normalizer, List<Normalization> steps, string source)
    {
        string type = normalizer.ValueKind == JsonValueKind.Object ? OptionalString(normalizer, "type") : null;
        switch (type)
        {
            case "Sequence":
                if (!normalizer.TryGetProperty("normalizers", out JsonElement list) || list.ValueKind != JsonValueKind.Array)
                {
                    throw Refuse(source, "its Sequence normalizer has no list of normalizers");
                }

                foreach (JsonElement item in list.EnumerateArray()) AddNormalizer(item, steps, source);
                return;

            case "Prepend":
                string prepend = OptionalString(normalizer, "prepend")
                    ?? throw Refuse(source, "its Prepend normalizer says nothing to prepend");
                steps.Add(new Normalization(prepend, null, null));
                return;

            case "Replace":
                if (!normalizer.TryGetProperty("pattern", out JsonElement pattern) || pattern.ValueKind != JsonValueKind.Object
                    || !pattern.TryGetProperty("String", out JsonElement from) || from.ValueKind != JsonValueKind.String
                    || string.IsNullOrEmpty(from.GetString()))
                {
                    throw Refuse(source, "its Replace normalizer has no plain-string pattern, and this reader implements only those");
                }

                string to = OptionalString(normalizer, "content")
                    ?? throw Refuse(source, "its Replace normalizer says nothing to replace with");
                steps.Add(new Normalization(null, from.GetString(), to));
                return;

            default:
                throw Refuse(source, $"its normalizer '{type ?? "(unnamed)"}' is not one this reader implements (Sequence, Prepend, Replace)");
        }
    }

    private static Dictionary<string, int> ReadVocabulary(JsonElement model, string source)
    {
        if (!model.TryGetProperty("vocab", out JsonElement vocab) || vocab.ValueKind != JsonValueKind.Object)
        {
            throw Refuse(source, "its model has no vocabulary object");
        }

        Dictionary<string, int> vocabulary = new Dictionary<string, int>(StringComparer.Ordinal);
        foreach (JsonProperty entry in vocab.EnumerateObject())
        {
            if (entry.Value.ValueKind != JsonValueKind.Number || !entry.Value.TryGetInt32(out int id) || id < 0)
            {
                throw Refuse(source, $"its vocabulary gives '{entry.Name}' a number that is not a whole number of at least 0");
            }

            vocabulary[entry.Name] = id;
        }

        if (vocabulary.Count == 0) throw Refuse(source, "its vocabulary is empty");
        return vocabulary;
    }

    private static (Dictionary<long, Merge> Merges, int Count) ReadMerges(
        JsonElement model, Dictionary<string, int> vocabulary, string source)
    {
        Dictionary<long, Merge> merges = new Dictionary<long, Merge>();
        if (!model.TryGetProperty("merges", out JsonElement list) || list.ValueKind == JsonValueKind.Null) return (merges, 0);
        if (list.ValueKind != JsonValueKind.Array) throw Refuse(source, "its merges are not a list");

        int rank = 0;
        foreach (JsonElement entry in list.EnumerateArray())
        {
            string left;
            string right;
            if (entry.ValueKind == JsonValueKind.String)
            {
                string text = entry.GetString();
                int space = text.IndexOf(' ');
                if (space <= 0 || space == text.Length - 1 || text.IndexOf(' ', space + 1) >= 0)
                {
                    throw Refuse(source, $"merge {rank} ('{text}') is not two pieces separated by one space");
                }

                left = text.Substring(0, space);
                right = text.Substring(space + 1);
            }
            else if (entry.ValueKind == JsonValueKind.Array && entry.GetArrayLength() == 2
                && entry[0].ValueKind == JsonValueKind.String && entry[1].ValueKind == JsonValueKind.String)
            {
                left = entry[0].GetString();
                right = entry[1].GetString();
            }
            else
            {
                throw Refuse(source, $"merge {rank} is neither \"a b\" nor [a, b]");
            }

            if (!vocabulary.TryGetValue(left, out int leftId) || !vocabulary.TryGetValue(right, out int rightId)
                || !vocabulary.TryGetValue(left + right, out int resultId))
            {
                throw Refuse(source, $"merge {rank} ('{left}' '{right}') names a piece or a result that is not in the vocabulary");
            }

            //tokenizers collects the merges into a map, so a pair listed twice keeps its LAST rank.
            merges[Key(leftId, rightId)] = new Merge(rank, resultId);
            rank++;
        }

        return (merges, rank);
    }

    private static AddedToken ReadAddedToken(JsonElement entry, int id, string source)
    {
        if (entry.ValueKind != JsonValueKind.Object) throw Refuse(source, $"added token {id} is not an object");

        string content = OptionalString(entry, "content");
        if (string.IsNullOrEmpty(content)) throw Refuse(source, $"added token {id} has no content");

        if (OptionalBool(entry, "normalized", source) || OptionalBool(entry, "lstrip", source)
            || OptionalBool(entry, "rstrip", source) || OptionalBool(entry, "single_word", source))
        {
            throw Refuse(source, $"added token '{content}' is normalized, strips spaces or matches single words only, "
                + "and this reader implements only tokens matched literally");
        }

        return new AddedToken(content, id, OptionalBool(entry, "special", source));
    }

    private static int ReadId(JsonElement entry, string name, string source)
    {
        if (entry.ValueKind != JsonValueKind.Object || !entry.TryGetProperty(name, out JsonElement value)
            || value.ValueKind != JsonValueKind.Number || !value.TryGetInt32(out int id) || id < 0)
        {
            throw Refuse(source, $"an added token has no whole-number '{name}'");
        }

        return id;
    }

    private static string OptionalString(JsonElement parent, string name)
    {
        return parent.TryGetProperty(name, out JsonElement value) && value.ValueKind == JsonValueKind.String
            ? value.GetString()
            : null;
    }

    private static bool OptionalBool(JsonElement parent, string name, string source)
    {
        if (!parent.TryGetProperty(name, out JsonElement value) || value.ValueKind == JsonValueKind.Null) return false;
        if (value.ValueKind == JsonValueKind.True) return true;
        if (value.ValueKind == JsonValueKind.False) return false;
        throw Refuse(source, $"its '{name}' is not true or false");
    }

    private static ModelLoadException Refuse(string source, string reason)
    {
        return new ModelLoadException($"The tokenizer '{source}' cannot be used: {reason}.");
    }

    private readonly record struct Merge(int Rank, int Result);

    private sealed record AddedToken(string Content, int Id, bool IsSpecial);

    /// <summary>One normalizer step: a prefix put in front of non-empty text, or a plain-string replacement.</summary>
    private sealed class Normalization
    {
        private readonly string prepend;
        private readonly string from;
        private readonly string to;

        internal Normalization(string prepend, string from, string to)
        {
            this.prepend = prepend;
            this.from = from;
            this.to = to;
        }

        internal string Apply(string text)
        {
            if (prepend != null) return text.Length == 0 ? text : prepend + text;
            return text.Replace(from, to, StringComparison.Ordinal);
        }
    }
}
