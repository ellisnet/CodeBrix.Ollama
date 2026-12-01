using System;
using System.Collections.Generic;
using System.IO;
using System.Text;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using CodeBrix.Ollama.Core;

namespace CodeBrix.Ollama.ModelManager; //was previously: gguf-py/gguf/vocab.py@b10221;

/// <summary>
/// The special tokens, merge table and chat template a checkpoint's tokenizer files carry, found the way the
/// inference engine's converter finds them.
/// </summary>
/// <remarks>
/// <para>
/// The lookup order is the part that matters and the part that is easy to get wrong. The identifiers of the
/// special tokens come from <c>config.json</c>'s <c>&lt;kind&gt;_token_id</c> entries, NOT from
/// <c>tokenizer_config.json</c> - a checkpoint whose tokenizer configuration names a token but whose model
/// configuration does not give it an identifier writes no identifier at all. The <c>add_&lt;kind&gt;_token</c>
/// flags and the chat template do come from <c>tokenizer_config.json</c>, and only when they are there: the
/// tokenizer class's own defaults are never consulted.
/// </para>
/// <para>
/// The merge table is read from <c>merges.txt</c>, and the first line is dropped ONLY when it starts with a
/// <c>#</c>. Several publishers' own tokenizers drop the first line unconditionally and so use one merge fewer;
/// what is written here is what the engine reads, because it is the engine that will run the model.
/// </para>
/// <para>
/// A CHECKPOINT READ THROUGH ITS <c>tokenizer.json</c> takes the engine's other branch, which reads that file
/// FIRST: the merge table comes out of it (and <c>merges.txt</c> is read only when it carries none); the
/// identifier of each special token the tokenizer configuration names is looked up by content in its added
/// tokens, so <c>config.json</c> only fills in a kind that lookup left empty; and its post-processor decides
/// whether a beginning-of-sequence, end-of-sequence or separator token is added. That last reading is the
/// engine's own deliberately crude one - it inspects the first and last pieces of a template and nothing in
/// between - and it is reproduced as it is, including the case where a template ends on a token other than the
/// end-of-sequence token and the configuration's end-of-sequence token is kept as an end-of-turn token instead.
/// </para>
/// </remarks>
internal sealed class SpecialVocabulary
{
    /// <summary>The kinds of special token that are looked for, in the order they are looked for.</summary>
    internal static readonly string[] SpecialTokenKinds = { "bos", "eos", "unk", "sep", "pad", "cls", "mask" };

    private readonly long? _vocabularySize;

    /// <summary>
    /// The kinds looked for by this read, which reading a post-processor can extend with <c>eot</c> and
    /// <c>eom</c>.
    /// </summary>
    private readonly List<string> _kinds = new List<string>(SpecialTokenKinds);

    private SpecialVocabulary(long? vocabularySize)
    {
        _vocabularySize = vocabularySize;
    }

    /// <summary>The merge table, in rank order.</summary>
    internal List<string> Merges { get; } = new List<string>();

    /// <summary>The identifiers found, keyed by kind, in the order they were found.</summary>
    internal OrderedDictionary<string, long> SpecialTokenIds { get; } =
        new OrderedDictionary<string, long>(StringComparer.Ordinal);

    /// <summary>The <c>add_&lt;kind&gt;_token</c> flags found, in the order they were found.</summary>
    internal OrderedDictionary<string, bool> AddSpecialTokens { get; } =
        new OrderedDictionary<string, bool>(StringComparer.Ordinal);

    /// <summary>The chat template, when there is one.</summary>
    internal string ChatTemplate { get; private set; }

    /// <summary>Reads the special vocabulary out of a checkpoint directory.</summary>
    /// <param name="directory">The checkpoint directory.</param>
    /// <param name="tokenizerConfig">The parsed <c>tokenizer_config.json</c>, or <see langword="null"/>.</param>
    /// <param name="config">The parsed <c>config.json</c>.</param>
    /// <param name="loadMerges">Whether to read <c>merges.txt</c>.</param>
    /// <param name="cancellationToken">A token that cancels the read.</param>
    /// <returns>The special vocabulary.</returns>
    internal static Task<SpecialVocabulary> LoadAsync(string directory, TokenizerConfig tokenizerConfig,
        HuggingFaceConfig config, bool loadMerges, CancellationToken cancellationToken)
    {
        return LoadAsync(directory, tokenizerConfig, config, loadMerges, null, cancellationToken);
    }

    /// <summary>Reads the special vocabulary out of a checkpoint directory, with the vocabulary size known.</summary>
    /// <param name="directory">The checkpoint directory.</param>
    /// <param name="tokenizerConfig">The parsed <c>tokenizer_config.json</c>, or <see langword="null"/>.</param>
    /// <param name="config">The parsed <c>config.json</c>.</param>
    /// <param name="loadMerges">Whether to read <c>merges.txt</c>.</param>
    /// <param name="vocabularySize">
    /// How many identifiers the vocabulary has, so that one outside it is left out; <see langword="null"/> when
    /// the caller does not know, which is the road the byte-level route takes.
    /// </param>
    /// <param name="cancellationToken">A token that cancels the read.</param>
    /// <returns>The special vocabulary.</returns>
    internal static async Task<SpecialVocabulary> LoadAsync(string directory, TokenizerConfig tokenizerConfig,
        HuggingFaceConfig config, bool loadMerges, long? vocabularySize,
        CancellationToken cancellationToken)
    {
        var vocabulary = new SpecialVocabulary(vocabularySize);
        vocabulary.ApplyTokenizerConfig(directory, tokenizerConfig, cancellationToken);
        vocabulary.ApplyModelConfig(config);
        if (loadMerges && vocabulary.Merges.Count == 0)
        {
            await vocabulary.LoadMergesAsync(directory, cancellationToken).ConfigureAwait(false);
        }

        return vocabulary;
    }

    /// <summary>
    /// Reads the special vocabulary of a checkpoint whose tokenizer is read out of its <c>tokenizer.json</c>,
    /// the way the engine's converter reads it when that file is present.
    /// </summary>
    /// <param name="directory">The checkpoint directory.</param>
    /// <param name="tokenizerConfig">The parsed <c>tokenizer_config.json</c>, or <see langword="null"/>.</param>
    /// <param name="config">The parsed <c>config.json</c>.</param>
    /// <param name="tokenizer">The parsed <c>tokenizer.json</c>.</param>
    /// <param name="cancellationToken">A token that cancels the read.</param>
    /// <returns>The special vocabulary, with the merge table.</returns>
    internal static async Task<SpecialVocabulary> LoadAsync(string directory, TokenizerConfig tokenizerConfig,
        HuggingFaceConfig config, TokenizerJson tokenizer, CancellationToken cancellationToken)
    {
        if (tokenizer == null)
        {
            throw new ArgumentNullException(nameof(tokenizer));
        }

        // The engine reads the special vocabulary with no vocabulary size on this road, as on the byte-level one.
        var vocabulary = new SpecialVocabulary(null);
        vocabulary.ApplyTokenizerJson(directory, tokenizerConfig, tokenizer, cancellationToken);
        vocabulary.ApplyModelConfig(config);
        if (vocabulary.Merges.Count == 0)
        {
            await vocabulary.LoadMergesAsync(directory, cancellationToken).ConfigureAwait(false);
        }

        return vocabulary;
    }

    private void ApplyTokenizerConfig(string directory, TokenizerConfig tokenizerConfig,
        CancellationToken cancellationToken)
    {
        if (tokenizerConfig == null)
        {
            return;
        }

        cancellationToken.ThrowIfCancellationRequested();
        ChatTemplate = ReadChatTemplate(directory, tokenizerConfig);
        for (int i = 0; i < SpecialTokenKinds.Length; i++)
        {
            string kind = SpecialTokenKinds[i];
            if (tokenizerConfig.TryGetAddSpecialToken(kind, out bool add))
            {
                AddSpecialTokens[kind] = add;
            }

            // The identifier a tokenizer configuration names is resolved through the added-token table of a
            // tokenizer.json, which a checkpoint on this path does not have; the identifier therefore comes
            // from config.json alone. This is deliberate, not an omission.
        }
    }

    private void ApplyTokenizerJson(string directory, TokenizerConfig tokenizerConfig, TokenizerJson tokenizer,
        CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        Merges.AddRange(tokenizer.Merges);

        // The tokenizer configuration's <kind>_token values, which reading the post-processor may rewrite - the
        // engine's converter writes its conclusions back into the configuration it is reading, and the lookups
        // that follow read them from there.
        bool hasConfig = tokenizerConfig != null && tokenizerConfig.HasEntries;
        var values = new Dictionary<string, TokenValue>(StringComparer.Ordinal);
        if (tokenizerConfig != null)
        {
            for (int i = 0; i < SpecialTokenKinds.Length; i++)
            {
                if (tokenizerConfig.TryGetSpecialTokenValue(SpecialTokenKinds[i], out JsonElement value))
                {
                    values[SpecialTokenKinds[i]] = TokenValue.FromElement(value);
                }
            }
        }

        if (!TokenValue.IsTruthy(Get(values, "bos")) && TokenValue.IsTruthy(Get(values, "cls")) && hasConfig)
        {
            values["bos"] = Get(values, "cls");
        }

        if (!TokenValue.IsTruthy(Get(values, "eos")) && TokenValue.IsTruthy(Get(values, "sep")) && hasConfig)
        {
            values["eos"] = Get(values, "sep");
        }

        if (tokenizer.PostProcessor.HasValue)
        {
            ApplyPostProcessor(tokenizer.PostProcessor.Value, hasConfig, values);
        }

        if (!hasConfig)
        {
            return;
        }

        ChatTemplate = ReadChatTemplate(directory, tokenizerConfig);
        for (int i = 0; i < _kinds.Count; i++)
        {
            string kind = _kinds[i];
            if (tokenizerConfig.TryGetAddSpecialToken(kind, out bool add))
            {
                AddSpecialTokens[kind] = add;
            }

            string content = Get(values, kind)?.Content;
            if (content == null)
            {
                continue;
            }

            // Only the first added token with that content counts, and its identifier is the one the file gives.
            IReadOnlyList<KeyValuePair<long, AddedToken>> added = tokenizer.AddedTokens;
            for (int j = 0; j < added.Count; j++)
            {
                if (string.Equals(added[j].Value.Content, content, StringComparison.Ordinal))
                {
                    SetSpecialToken(kind, added[j].Key);
                    break;
                }
            }
        }
    }

    private void ApplyPostProcessor(JsonElement postProcessor, bool hasConfig, Dictionary<string, TokenValue> values)
    {
        var processors = new List<JsonElement>();
        if (postProcessor.TryGetProperty("processors", out JsonElement list) && list.ValueKind == JsonValueKind.Array)
        {
            foreach (JsonElement processor in list.EnumerateArray())
            {
                processors.Add(processor);
            }
        }
        else
        {
            processors.Add(postProcessor);
        }

        foreach (JsonElement processor in processors)
        {
            string type = TokenizerJson.ReadString(processor, "type");
            if (string.Equals(type, "RobertaProcessing", StringComparison.Ordinal))
            {
                ApplyRobertaProcessing(processor, hasConfig, values);
            }
            else if (string.Equals(type, "TemplateProcessing", StringComparison.Ordinal))
            {
                ApplyTemplateProcessing(processor, hasConfig, values);
            }
        }
    }

    private void ApplyRobertaProcessing(JsonElement processor, bool hasConfig, Dictionary<string, TokenValue> values)
    {
        AddSpecialTokens["bos"] = true;
        AddSpecialTokens["eos"] = true;
        AddSpecialTokens["sep"] = true;
        if (!TokenValue.IsTruthy(Get(values, "cls")) && hasConfig)
        {
            values["cls"] = FirstOf(processor, "cls") ?? Get(values, "bos");
        }

        if (!TokenValue.IsTruthy(Get(values, "sep")) && hasConfig)
        {
            values["sep"] = FirstOf(processor, "sep") ?? Get(values, "eos");
        }
    }

    private void ApplyTemplateProcessing(JsonElement processor, bool hasConfig,
        Dictionary<string, TokenValue> values)
    {
        List<JsonElement> single = ArrayOf(processor, "single");
        List<JsonElement> pair = ArrayOf(processor, "pair");
        TokenValue first = null;
        TokenValue last = null;
        if (single.Count > 1)
        {
            first = SpecialTokenOf(single[0]);
            if (TokenValue.IsTruthy(first))
            {
                if (!hasConfig)
                {
                    values["bos"] = first;
                }
                else if (!TokenValue.AreEqual(first, Get(values, "bos"))
                    && !TokenValue.AreEqual(first, Get(values, "cls")))
                {
                    if (!TokenValue.IsTruthy(Get(values, "bos")))
                    {
                        values["bos"] = first;
                    }

                    if (!TokenValue.IsTruthy(Get(values, "cls")))
                    {
                        values["cls"] = first;
                    }
                }

                AddSpecialTokens["bos"] = TokenValue.AreEqual(first, Get(values, "bos"))
                    || TokenValue.AreEqual(first, Get(values, "cls"));
            }

            last = SpecialTokenOf(single[single.Count - 1]);
            if (TokenValue.IsTruthy(last))
            {
                if (!hasConfig)
                {
                    values["eos"] = last;
                }
                else if (!TokenValue.AreEqual(last, Get(values, "eos")))
                {
                    // A template that ends on another token makes that token the end of sequence, and keeps the
                    // configuration's own end-of-sequence token as an end-of-turn token - or end-of-message,
                    // when end-of-turn is already taken.
                    if (!_kinds.Contains("eot"))
                    {
                        _kinds.Add("eot");
                        values["eot"] = Get(values, "eos");
                    }
                    else if (!_kinds.Contains("eom"))
                    {
                        _kinds.Add("eom");
                        values["eom"] = Get(values, "eos");
                    }

                    values["eos"] = last;
                }

                AddSpecialTokens["eos"] = TokenValue.AreEqual(last, Get(values, "eos"));
            }
        }

        if (pair.Count == 0)
        {
            return;
        }

        int start = TokenValue.IsTruthy(first) && TokenValue.AreEqual(SpecialTokenOf(pair[0]), first) ? 1 : 0;
        int end = TokenValue.IsTruthy(last) && TokenValue.AreEqual(SpecialTokenOf(pair[pair.Count - 1]), last)
            ? pair.Count - 1
            : pair.Count;
        if (end <= start)
        {
            return;
        }

        List<JsonElement> sequence = pair.GetRange(start, end - start);
        string a = SequenceOf(sequence[0]);
        string b = SequenceOf(sequence[sequence.Count - 1]);
        if (!string.Equals(a, "A", StringComparison.Ordinal) || !string.Equals(b, "B", StringComparison.Ordinal)
            || sequence.Count <= 2)
        {
            return;
        }

        // A [sep] [eos] B: what sits between the two sequences decides whether a separator is added.
        List<JsonElement> middle = sequence.GetRange(1, sequence.Count - 2);
        bool addSeparator = false;
        TokenValue entry = SpecialTokenOf(middle[0]);
        if (TokenValue.IsTruthy(entry)
            && (TokenValue.AreEqual(entry, Get(values, "sep")) || TokenValue.AreEqual(entry, Get(values, "eos")))
            && !TokenValue.IsTruthy(last))
        {
            addSeparator = true;
        }

        if (middle.Count == 2)
        {
            TokenValue second = SpecialTokenOf(middle[1]);
            if (TokenValue.IsTruthy(second)
                && (TokenValue.AreEqual(second, Get(values, "sep"))
                    || TokenValue.AreEqual(second, Get(values, "eos"))))
            {
                addSeparator = true;
            }
        }

        AddSpecialTokens["sep"] = addSeparator;
        if (addSeparator && !TokenValue.IsTruthy(Get(values, "sep")) && hasConfig)
        {
            values["sep"] = Get(values, "eos");
        }
    }

    private static TokenValue Get(Dictionary<string, TokenValue> values, string kind)
    {
        return values.TryGetValue(kind, out TokenValue value) ? value : null;
    }

    private static List<JsonElement> ArrayOf(JsonElement element, string name)
    {
        var items = new List<JsonElement>();
        if (element.TryGetProperty(name, out JsonElement list) && list.ValueKind == JsonValueKind.Array)
        {
            foreach (JsonElement item in list.EnumerateArray())
            {
                items.Add(item);
            }
        }

        return items;
    }

    /// <summary>The first entry of a two-entry array such as RoBERTa's <c>["&lt;s&gt;", 0]</c>.</summary>
    private static TokenValue FirstOf(JsonElement processor, string name)
    {
        return processor.TryGetProperty(name, out JsonElement list) && list.ValueKind == JsonValueKind.Array
            && list.GetArrayLength() > 0
                ? TokenValue.FromElement(list[0])
                : null;
    }

    /// <summary>The identifier of a template piece that is a special token, or <see langword="null"/>.</summary>
    private static TokenValue SpecialTokenOf(JsonElement piece)
    {
        return piece.ValueKind == JsonValueKind.Object
            && piece.TryGetProperty("SpecialToken", out JsonElement token)
            && token.ValueKind == JsonValueKind.Object
            && token.TryGetProperty("id", out JsonElement id)
            && id.ValueKind != JsonValueKind.Null
                ? TokenValue.FromElement(id)
                : null;
    }

    /// <summary>The identifier of a template piece that is a sequence, or <see langword="null"/>.</summary>
    private static string SequenceOf(JsonElement piece)
    {
        return piece.ValueKind == JsonValueKind.Object
            && piece.TryGetProperty("Sequence", out JsonElement sequence)
                ? TokenizerJson.ReadString(sequence, "id")
                : null;
    }

    private static string ReadChatTemplate(string directory, TokenizerConfig tokenizerConfig)
    {
        string jinja = Path.Combine(directory, "chat_template.jinja");
        if (File.Exists(jinja))
        {
            return File.ReadAllText(jinja, Encoding.UTF8);
        }

        string json = Path.Combine(directory, "chat_template.json");
        if (File.Exists(json))
        {
            using (JsonDocument document = JsonDocument.Parse(File.ReadAllBytes(json)))
            {
                if (document.RootElement.ValueKind == JsonValueKind.Object
                    && document.RootElement.TryGetProperty("chat_template", out JsonElement template)
                    && template.ValueKind == JsonValueKind.String)
                {
                    return template.GetString();
                }
            }
        }

        return tokenizerConfig.ChatTemplate;
    }

    private void ApplyModelConfig(HuggingFaceConfig config)
    {
        for (int i = 0; i < _kinds.Count; i++)
        {
            string kind = _kinds[i];
            if (config.TryGetInt64(new[] { kind + "_token_id" }, out long id))
            {
                SetSpecialToken(kind, id);
            }
        }
    }

    private void SetSpecialToken(string kind, long id)
    {
        if (id < 0)
        {
            throw new CheckpointFormatException("The checkpoint's config.json gives the " + kind +
                " token the identifier " + id + ".");
        }

        if (_vocabularySize.HasValue && id >= _vocabularySize.Value)
        {
            // The engine warns and skips an identifier the vocabulary cannot hold rather than writing it.
            return;
        }

        if (!SpecialTokenIds.ContainsKey(kind))
        {
            SpecialTokenIds[kind] = id;
        }
    }

    private async Task LoadMergesAsync(string directory, CancellationToken cancellationToken)
    {
        string path = Path.Combine(directory, "merges.txt");
        if (!File.Exists(path))
        {
            return;
        }

        string[] lines = await File.ReadAllLinesAsync(path, Encoding.UTF8, cancellationToken)
            .ConfigureAwait(false);
        Merges.AddRange(Gpt2MergeTable.Parse(lines));
    }

    /// <summary>
    /// A special token as a tokenizer configuration or a post-processor gives it: a string, or something else
    /// - an object carrying the content, most often - that the engine's converter compares and tests as the
    /// value it is rather than as the content inside it.
    /// </summary>
    private sealed class TokenValue
    {
        private TokenValue(string text, string content, string raw, bool truthy)
        {
            Text = text;
            Content = content;
            Raw = raw;
            Truthy = truthy;
        }

        /// <summary>The value when it is a string, otherwise <see langword="null"/>.</summary>
        internal string Text { get; }

        /// <summary>The token's content: the string itself, or an object's <c>content</c> string.</summary>
        internal string Content { get; }

        /// <summary>The JSON text of a value that is not a string, which is what makes two of them equal.</summary>
        private string Raw { get; }

        /// <summary>Whether the value counts as present: not empty, not false, not zero.</summary>
        private bool Truthy { get; }

        internal static TokenValue FromElement(JsonElement element)
        {
            switch (element.ValueKind)
            {
                case JsonValueKind.String:
                    string text = element.GetString();
                    return new TokenValue(text, text, null, text.Length > 0);
                case JsonValueKind.Object:
                    string content = TokenizerJson.ReadString(element, "content");
                    bool any;
                    using (JsonElement.ObjectEnumerator properties = element.EnumerateObject())
                    {
                        any = properties.MoveNext();
                    }

                    return new TokenValue(null, content, element.GetRawText(), any);
                case JsonValueKind.Array:
                    return new TokenValue(null, null, element.GetRawText(), element.GetArrayLength() > 0);
                case JsonValueKind.Number:
                    return new TokenValue(null, null, element.GetRawText(),
                        !element.TryGetDouble(out double number) || number != 0);
                case JsonValueKind.True:
                    return new TokenValue(null, null, "true", true);
                case JsonValueKind.False:
                    return new TokenValue(null, null, "false", false);
                default:
                    return null;
            }
        }

        internal static bool IsTruthy(TokenValue value)
        {
            return value != null && value.Truthy;
        }

        internal static bool AreEqual(TokenValue left, TokenValue right)
        {
            if (left == null || right == null)
            {
                return left == null && right == null;
            }

            if (left.Text != null || right.Text != null)
            {
                return left.Text != null && right.Text != null
                    && string.Equals(left.Text, right.Text, StringComparison.Ordinal);
            }

            return string.Equals(left.Raw, right.Raw, StringComparison.Ordinal);
        }
    }
}
