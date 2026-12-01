using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using SilverAssertions;
using Xunit;

namespace CodeBrix.Ollama.ModelRunner.Tests;

/// <summary>
/// VoxCPM2's text side: the prompt text built from a description, the whitespace collapsed by Python's rule, the
/// publisher's tokenizer read from <c>tokenizer.json</c> and applied the way Hugging Face <c>tokenizers</c> applies
/// it, the multi-character Chinese split, and the audio-start token. The vectors are the graph contract's and nine
/// more, all provisional; see <see cref="VoxCpm2Fixtures"/>.
/// </summary>
public sealed class VoxCpm2TokenizerTests
{
    /// <summary>The indexes of the ten vectors.</summary>
    public static TheoryData<int> VectorIndexes()
    {
        TheoryData<int> indexes = new TheoryData<int>();
        for (int i = 0; i < 10; i++) indexes.Add(i);
        return indexes;
    }

    /// <summary>The graph contract's example is its own ids, with 101 appended after L = 19 is taken.</summary>
    [Fact]
    public void Encode_gives_the_contracts_example_ids_with_the_audio_start_token_after_them()
    {
        //Arrange
        VoxCpm2TextTokenizer tokenizer = VoxCpm2Fixtures.Tokenizer();

        //Act
        VoxCpm2TokenizedText prompt = tokenizer.Encode(VoxCpm2Prompt.Build(null, VoxCpm2Fixtures.ContractExample));

        //Assert
        prompt.TextLength.Should().Be(19);
        prompt.Ids.Should().Equal(VoxCpm2Fixtures.ContractExampleIds.Concat(new long[] { 101 }));
        prompt.Tokens.Should().Equal("▁(", "A", "▁young", "▁woman", ",", "▁gentle", "▁and", "▁sweet", "▁voice", ")",
            "Hello", ",", "▁world", ".", "▁", "你", "好", "世", "界");
    }

    /// <summary>Every vector's description and text build its prepared text, which tokenizes to its tokens and ids.</summary>
    [Theory]
    [MemberData(nameof(VectorIndexes))]
    public void Each_vector_builds_and_tokenizes_as_the_reference_recipe_does(int index)
    {
        //Arrange
        VoxCpm2Fixtures.Vector vector = VoxCpm2Fixtures.Vectors()[index];
        VoxCpm2TextTokenizer tokenizer = VoxCpm2Fixtures.Tokenizer();

        //Act
        string prepared = VoxCpm2Prompt.Build(vector.Description, vector.Text);
        VoxCpm2TokenizedText prompt = tokenizer.Encode(prepared);

        //Assert
        prepared.Should().Be(vector.Prepared);
        prompt.Tokens.Should().Equal(vector.Tokens);
        prompt.Ids.Take(prompt.TextLength).Should().Equal(vector.Ids);
        prompt.Ids.Last().Should().Be(101);
    }

    /// <summary>A character the vocabulary lacks becomes its UTF-8 bytes as &lt;0xXX&gt; tokens, ids 1089 + byte.</summary>
    [Fact]
    public void A_character_outside_the_vocabulary_falls_back_to_its_bytes()
    {
        //Arrange
        VoxCpm2TextTokenizer tokenizer = VoxCpm2Fixtures.Tokenizer();

        //Act
        VoxCpm2TokenizedText prompt = tokenizer.Encode("日本語のテキストも読めます。");

        //Assert
        prompt.Tokens.Should().ContainInOrder("も", "<0xE8>", "<0xAA>", "<0xAD>", "め");
        prompt.Ids.Should().ContainInOrder(1089 + 0xE8, 1089 + 0xAA, 1089 + 0xAD);
    }

    /// <summary>A multi-character CJK token is split into its characters and its ▁ is dropped; a lone ▁ stays.</summary>
    [Fact]
    public void A_multi_character_chinese_token_is_split_and_loses_its_space_marker()
    {
        //Arrange
        VoxCpm2TextTokenizer tokenizer = VoxCpm2Fixtures.Tokenizer();

        //Act
        List<string> tokens = tokenizer.Tokens("今天天气真不错，我们去公园散步吧。", out string control);

        //Assert
        control.Should().BeNull();
        tokens.First().Should().Be("▁");
        tokens.Skip(1).Should().OnlyContain(t => t.Length == 1);
        VoxCpm2TextTokenizer.IsMultiCharacterCjk("你好").Should().BeTrue();
        VoxCpm2TextTokenizer.IsMultiCharacterCjk("▁你好").Should().BeFalse();
        VoxCpm2TextTokenizer.IsMultiCharacterCjk("你").Should().BeFalse();
        VoxCpm2TextTokenizer.IsMultiCharacterCjk("テキスト").Should().BeFalse();
    }

    /// <summary>An added token in the text is refused by name, rather than smuggled into the prompt as a control token.</summary>
    [Theory]
    [InlineData("Hello <|audio_start|> there", "<|audio_start|>")]
    [InlineData("<|im_end|>", "<|im_end|>")]
    [InlineData("a</s>b", "</s>")]
    public void Encode_refuses_a_control_token_in_the_text(string text, string token)
    {
        //Arrange
        VoxCpm2TextTokenizer tokenizer = VoxCpm2Fixtures.Tokenizer();

        //Act
        Action act = () => tokenizer.Encode(text);

        //Assert
        act.Should().Throw<ArgumentException>().WithMessage("*'" + token + "'*control token*");
    }

    /// <summary>
    /// Added tokens are cut out of the raw text first, and every piece around them is normalized on its own - so
    /// each piece gets its own ▁ - which is what the reference's tokenizer does too.
    /// </summary>
    [Fact]
    public void The_pieces_around_an_added_token_are_normalized_one_by_one()
    {
        //Arrange
        VoxCpm2TextTokenizer tokenizer = VoxCpm2Fixtures.Tokenizer();

        //Act
        List<string> tokens = tokenizer.Tokens("and<|im_end|>and", out string control);

        //Assert
        control.Should().Be("<|im_end|>");
        tokens.Should().Equal("▁and", "<|im_end|>", "▁and");
    }

    /// <summary>The description goes in ASCII parentheses straight in front of the text, stripped; a blank one is no description.</summary>
    [Theory]
    [InlineData("A deep voice", "Hi.", "(A deep voice)Hi.")]
    [InlineData("  A deep voice \n", "Hi.", "(A deep voice)Hi.")]
    [InlineData(null, "Hi.", "Hi.")]
    [InlineData("", "Hi.", "Hi.")]
    [InlineData(" \t\u001c ", "Hi.", "Hi.")]
    [InlineData("A  deep\tvoice", " Hi  there. ", "(A deep voice) Hi there. ")]
    public void Build_puts_the_stripped_description_in_parentheses_before_the_text(
        string description, string text, string expected)
    {
        //Arrange, act and assert
        VoxCpm2Prompt.Build(description, text).Should().Be(expected);
    }

    /// <summary>Whitespace runs collapse by Python's \s, which reaches U+001C..U+001F where .NET's does not, and nothing is stripped.</summary>
    [Fact]
    public void Collapse_uses_pythons_whitespace_and_strips_nothing()
    {
        //Arrange
        string text = "\na\u001c\u001fb\r\n\tc\u3000\u00a0d\u2028e\u200bf ";

        //Act
        string collapsed = VoxCpm2Prompt.Collapse(text);

        //Assert
        collapsed.Should().Be(" a b c d e\u200bf ");
        char.IsWhiteSpace('\u001c').Should().BeFalse();
        VoxCpm2Prompt.IsPythonWhiteSpace('\u001c').Should().BeTrue();
        VoxCpm2Prompt.IsPythonWhiteSpace('\u001f').Should().BeTrue();
        VoxCpm2Prompt.IsPythonWhiteSpace('\u200b').Should().BeFalse();
    }

    /// <summary>
    /// Merges are applied one at a time, lowest rank first and leftmost first, as tokenizers' heap does - which
    /// differs from merging every occurrence of the best pair at once when a merge uses a token a higher-ranked
    /// merge creates.
    /// </summary>
    [Fact]
    public void Merges_follow_the_heap_order_not_all_occurrences_at_once()
    {
        //Arrange: "a a" is rank 1 and "aa a" rank 0. Over "aaaa", merging every "a a" at once would give
        //[aa, aa]; one at a time gives aa, then aaa at once (rank 0), then nothing.
        SentencePieceBpeTokenizer tokenizer = Synthetic(
            new Dictionary<string, int> { ["<unk>"] = 0, ["a"] = 1, ["aa"] = 2, ["aaa"] = 3, ["▁"] = 4 },
            new[] { "aa a", "a a" },
            normalizer: "null");

        //Act
        string[] tokens = tokenizer.Tokenize("aaaa").Select(t => t.Text).ToArray();

        //Assert
        tokens.Should().Equal("aaa", "a");
    }

    /// <summary>Of two pairs of the same rank, the leftmost merges first.</summary>
    [Fact]
    public void Equal_ranks_merge_leftmost_first()
    {
        //Arrange
        SentencePieceBpeTokenizer tokenizer = Synthetic(
            new Dictionary<string, int> { ["<unk>"] = 0, ["a"] = 1, ["aa"] = 2 },
            new[] { "a a" },
            normalizer: "null");

        //Act
        string[] tokens = tokenizer.Tokenize("aaa").Select(t => t.Text).ToArray();

        //Assert
        tokens.Should().Equal("aa", "a");
    }

    /// <summary>Without byte tokens, characters the vocabulary lacks become the unknown token, consecutive ones fused.</summary>
    [Fact]
    public void Unknown_characters_fuse_when_there_is_no_byte_fallback()
    {
        //Arrange
        SentencePieceBpeTokenizer tokenizer = Synthetic(
            new Dictionary<string, int> { ["<unk>"] = 0, ["▁"] = 1, ["a"] = 2 },
            Array.Empty<string>(),
            byteFallback: false);

        //Act
        SentencePieceBpeToken[] tokens = tokenizer.Tokenize("a xyz a").ToArray();

        //Assert
        tokens.Select(t => t.Id).Should().Equal(1, 2, 1, 0, 1, 2);
    }

    /// <summary>A file this reader does not implement is refused, never tokenized wrongly.</summary>
    [Theory]
    [InlineData("pre_tokenizer")]
    [InlineData("dropout")]
    [InlineData("normalizer")]
    [InlineData("merge")]
    [InlineData("model")]
    [InlineData("added")]
    public void Parse_refuses_what_it_does_not_implement(string what)
    {
        //Arrange
        string preTokenizer = what == "pre_tokenizer" ? "{\"type\":\"Metaspace\"}" : "null";
        string dropout = what == "dropout" ? "0.1" : "null";
        string normalizer = what == "normalizer" ? "{\"type\":\"NFKC\"}" : "null";
        string merges = what == "merge" ? "[\"a q\"]" : "[]";
        string type = what == "model" ? "Unigram" : "BPE";
        string added = what == "added"
            ? "[{\"id\":0,\"content\":\"<unk>\",\"normalized\":true,\"special\":true}]"
            : "[]";
        string json = "{\"added_tokens\":" + added + ",\"normalizer\":" + normalizer + ",\"pre_tokenizer\":" + preTokenizer
            + ",\"model\":{\"type\":\"" + type + "\",\"dropout\":" + dropout + ",\"unk_token\":\"<unk>\",\"vocab\":{\"<unk>\":0,\"a\":1},\"merges\":"
            + merges + "}}";

        //Act
        Action act = () => SentencePieceBpeTokenizer.Parse(json, null, "synthetic");

        //Assert
        act.Should().Throw<ModelLoadException>();
    }

    /// <summary>
    /// The check numbers of the graph contract (section 8.1), and the ten vectors, on the WHOLE published tokenizer:
    /// gated, because the file is in the speech store rather than the repository.
    /// </summary>
    [EnvGatedFact(TestGates.LiveTests)]
    public void The_published_tokenizer_has_the_contracts_check_numbers_and_gives_the_vectors()
    {
        //Arrange
        (string tokenizerPath, string configPath) = PublishedTokenizer();
        if (tokenizerPath == null) Assert.Skip("Set CODEBRIX_OLLAMA_SPEECH_STORE to the store holding the VoxCPM2 bundle.");

        //Act
        VoxCpm2TextTokenizer tokenizer = new VoxCpm2TextTokenizer(
            SentencePieceBpeTokenizer.Parse(File.ReadAllText(tokenizerPath), File.ReadAllText(configPath), tokenizerPath),
            new[] { 101 });

        //Assert
        SentencePieceBpeTokenizer inner = tokenizer.Inner;
        inner.VocabularyCount.Should().Be(73440);
        inner.Size.Should().Be(73448);
        inner.MergeCount.Should().Be(104297);
        inner.UnknownId.Should().Be(0);
        inner.TryGetId("<0x00>", out int first).Should().BeTrue();
        inner.TryGetId("<0xFF>", out int last).Should().BeTrue();
        first.Should().Be(1089);
        last.Should().Be(1344);
        inner.TryGetId("<|audio_start|>", out int audioStart).Should().BeTrue();
        audioStart.Should().Be(101);
        tokenizer.MultiCharacterCjkCount.Should().Be(19400);

        foreach (VoxCpm2Fixtures.Vector vector in VoxCpm2Fixtures.Vectors())
        {
            VoxCpm2TokenizedText prompt = tokenizer.Encode(VoxCpm2Prompt.Build(vector.Description, vector.Text));
            prompt.Tokens.Should().Equal(vector.Tokens);
            prompt.Ids.Take(prompt.TextLength).Should().Equal(vector.Ids);
        }
    }

    /// <summary>The store's VoxCPM2 bundle's tokenizer files, read out of its manifest; nulls when the store is not named.</summary>
    internal static (string Tokenizer, string Config) PublishedTokenizer()
    {
        string store = Environment.GetEnvironmentVariable("CODEBRIX_OLLAMA_SPEECH_STORE");
        if (string.IsNullOrWhiteSpace(store)) return (null, null);

        string manifest = Path.Combine(store.Trim(), "manifests", "hf.co", "openbmb", "VoxCPM2",
            "7936080b41163874f38610f46f438e2c0757f9fd-onnx");
        using JsonDocument document = JsonDocument.Parse(File.ReadAllText(manifest));
        Dictionary<string, string> files = new Dictionary<string, string>(StringComparer.Ordinal);
        foreach (JsonElement layer in document.RootElement.GetProperty("layers").EnumerateArray())
        {
            if (!layer.TryGetProperty("name", out JsonElement name)) continue;
            files[name.GetString()] = Path.Combine(store.Trim(), "blobs", layer.GetProperty("digest").GetString().Replace(':', '-'));
        }

        return (files["tokenizer.json"], files["tokenizer_config.json"]);
    }

    private static SentencePieceBpeTokenizer Synthetic(
        Dictionary<string, int> vocabulary, string[] merges, string normalizer = null, bool byteFallback = true)
    {
        string normalizerJson = normalizer ?? "{\"type\":\"Sequence\",\"normalizers\":[{\"type\":\"Prepend\",\"prepend\":\"▁\"},"
            + "{\"type\":\"Replace\",\"pattern\":{\"String\":\" \"},\"content\":\"▁\"}]}";
        string json = JsonSerializer.Serialize(new Dictionary<string, object>
        {
            ["added_tokens"] = Array.Empty<object>(),
            ["normalizer"] = null,
            ["pre_tokenizer"] = null,
            ["model"] = new Dictionary<string, object>
            {
                ["type"] = "BPE",
                ["dropout"] = null,
                ["unk_token"] = "<unk>",
                ["fuse_unk"] = true,
                ["byte_fallback"] = byteFallback,
                ["vocab"] = vocabulary,
                ["merges"] = merges,
            },
        });
        json = json.Replace("\"normalizer\":null", "\"normalizer\":" + normalizerJson, StringComparison.Ordinal);
        return SentencePieceBpeTokenizer.Parse(json, null, "synthetic");
    }
}
