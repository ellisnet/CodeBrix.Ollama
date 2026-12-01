using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Text.Json.Nodes;
using System.Threading.Tasks;
using SilverAssertions;
using Xunit;

namespace CodeBrix.Ollama.ModelManager.Tests;

/// <summary>
/// Covers the road that reads a byte-level BPE <c>tokenizer.json</c>: both forms of merge table, the token type
/// of each kind of added token, the padding of a vocabulary shorter than the configured size, the special
/// tokens and flags read through the tokenizer's added tokens and post-processor, and how the pre-tokenizer is
/// named - or refused - from what the file declares.
/// </summary>
/// <remarks>
/// The tokenizer is a small synthetic one in the Llama 3 shape: seven model tokens, then added tokens of every
/// kind - two control tokens, an audio-code token, a padding token marked special, a token that merely looks
/// special, a token holding a SentencePiece space, and one whose text the model's vocabulary already holds -
/// and a configured vocabulary of sixteen, so that the last three identifiers are padding.
/// </remarks>
public sealed class TokenizerJsonBpeTokenizerExportTests
{
    private static readonly string[] Vocabulary = { "a", "b", "c", "Ġ", "ab", "Ġab", "hello" };

    private static readonly (string, string)[] MergePairs = { ("a", "b"), ("Ġ", "ab"), ("a b", "c") };

    private static readonly (long Id, string Content, bool Special, bool Normalized)[] Added =
    {
        (7, "<|begin_of_text|>", true, false),
        (8, "<|eot_id|>", true, false),
        (9, "<custom_token_0>", false, true),
        (10, "<custom_token_1>", true, true),
        (11, "<|reserved|>", false, false),
        (12, "▁word", false, false),
        (6, "hello", false, false),
        (13, "<|end_of_text|>", true, false),
    };

    [Fact]
    public async Task LoadAsync_types_each_kind_of_token_the_way_the_engine_does()
    {
        //Act
        TokenizerExport export = await LoadAsync(Tokenizer());

        //Assert
        export.Model.Should().Be("gpt2");
        export.Scores.Should().BeEmpty();
        export.Tokens.Take(6).Should().Equal("a", "b", "c", "Ġ", "ab", "Ġab");
        export.TokenTypes.Take(6).Should().OnlyContain(type => type == (int)GgufTokenType.Normal);

        //Added and special, or added and merely looking special: control.
        export.TokenTypes[7].Should().Be((int)GgufTokenType.Control);
        export.TokenTypes[8].Should().Be((int)GgufTokenType.Control);
        export.TokenTypes[10].Should().Be((int)GgufTokenType.Control);
        export.TokenTypes[11].Should().Be((int)GgufTokenType.Control);
        export.TokenTypes[13].Should().Be((int)GgufTokenType.Control);

        //Added and not special: user-defined, with a SentencePiece space written as a space.
        export.TokenTypes[9].Should().Be((int)GgufTokenType.UserDefined);
        export.TokenTypes[12].Should().Be((int)GgufTokenType.UserDefined);
        export.Tokens[12].Should().Be(" word");
    }

    [Fact]
    public async Task LoadAsync_types_an_added_token_the_model_vocabulary_already_holds_by_its_added_flags()
    {
        //Act
        TokenizerExport export = await LoadAsync(Tokenizer());

        //Assert
        export.Tokens[6].Should().Be("hello");
        export.TokenTypes[6].Should().Be((int)GgufTokenType.UserDefined);
    }

    [Fact]
    public async Task LoadAsync_pads_the_vocabulary_up_to_the_configured_size()
    {
        //Act
        TokenizerExport export = await LoadAsync(Tokenizer());

        //Assert
        export.Tokens.Should().HaveCount(16);
        export.Tokens.Skip(14).Should().Equal("[PAD14]", "[PAD15]");
        export.TokenTypes.Skip(14).Should().OnlyContain(type => type == (int)GgufTokenType.Unused);
    }

    [Fact]
    public async Task LoadAsync_without_a_configured_size_writes_exactly_the_tokenizers_vocabulary()
    {
        //Act
        TokenizerExport export = await LoadAsync(Tokenizer(), "{\"model_type\": \"llama\"}");

        //Assert
        export.Tokens.Should().HaveCount(14);
    }

    [Fact]
    public async Task LoadAsync_refuses_a_vocabulary_that_runs_past_the_configured_size()
    {
        //Act
        Func<Task> act = () => LoadAsync(Tokenizer(), "{\"model_type\": \"llama\", \"vocab_size\": 10}");

        //Assert
        (await act.Should().ThrowAsync<CheckpointFormatException>()).Which.Message
            .Should().Contain("outside the vocabulary size");
    }

    [Fact]
    public async Task LoadAsync_reads_merges_written_as_pairs_and_encodes_a_space_inside_a_piece()
    {
        //Act
        TokenizerExport export = await LoadAsync(Tokenizer(mergesAsPairs: true));

        //Assert
        export.Merges.Should().Equal("a b", "Ġ ab", "aĠb c");
    }

    [Fact]
    public async Task LoadAsync_reads_merges_written_as_strings_exactly_as_they_are()
    {
        //Arrange
        string tokenizer = TokenizerJsonFixture.Build(Vocabulary, new[] { ("a", "b"), ("Ġ", "ab") }, false, Added,
            TokenizerJsonFixture.Llama3PreTokenizer());

        //Act
        TokenizerExport export = await LoadAsync(tokenizer);

        //Assert
        export.Merges.Should().Equal("a b", "Ġ ab");
    }

    [Fact]
    public async Task LoadAsync_reads_merges_txt_when_the_tokenizer_json_carries_no_merges()
    {
        //Arrange
        string tokenizer = TokenizerJsonFixture.Build(Vocabulary, Array.Empty<(string, string)>(), true, Added,
            TokenizerJsonFixture.Llama3PreTokenizer());
        var files = new Dictionary<string, string> { ["merges.txt"] = "#version: 0.2\na b\nĠ ab\n" };

        //Act
        TokenizerExport export = await LoadAsync(tokenizer, files: files);

        //Assert
        export.Merges.Should().Equal("a b", "Ġ ab");
    }

    [Fact]
    public void Parse_refuses_a_table_that_mixes_the_two_forms_of_merge()
    {
        //Arrange
        JsonObject root = JsonNode.Parse(Tokenizer()).AsObject();
        root["model"]["merges"] = new JsonArray { "a b", new JsonArray { "Ġ", "ab" } };

        //Act
        Action act = () => TokenizerJson.Parse(Encoding.UTF8.GetBytes(root.ToJsonString()), "tokenizer.json");

        //Assert
        act.Should().Throw<CheckpointFormatException>().Which.Message.Should().Contain("mixes");
    }

    [Fact]
    public void Parse_refuses_a_merge_in_neither_form()
    {
        //Arrange
        JsonObject root = JsonNode.Parse(Tokenizer()).AsObject();
        root["model"]["merges"] = new JsonArray { new JsonArray { "a", "b", "c" } };

        //Act
        Action act = () => TokenizerJson.Parse(Encoding.UTF8.GetBytes(root.ToJsonString()), "tokenizer.json");

        //Assert
        act.Should().Throw<CheckpointFormatException>().Which.Message.Should().Contain("neither");
    }

    [Fact]
    public void Parse_reads_the_added_tokens_with_their_identifiers_and_flags()
    {
        //Act
        TokenizerJson tokenizer = TokenizerJson.Parse(Encoding.UTF8.GetBytes(Tokenizer()), "tokenizer.json");

        //Assert
        tokenizer.ModelType.Should().Be("BPE");
        tokenizer.ByteFallback.Should().Be(false);
        tokenizer.IgnoreMerges.Should().Be(true);
        tokenizer.DecoderType.Should().Be("ByteLevel");
        tokenizer.Vocabulary.Should().HaveCount(7);
        tokenizer.AddedTokens.Should().HaveCount(Added.Length);
        tokenizer.AddedTokens[2].Key.Should().Be(9L);
        tokenizer.AddedTokens[2].Value.Content.Should().Be("<custom_token_0>");
        tokenizer.AddedTokens[2].Value.Special.Should().BeFalse();
        tokenizer.AddedTokens[2].Value.Normalized.Should().BeTrue();
        tokenizer.AddedTokens[3].Value.Special.Should().BeTrue();
    }

    [Fact]
    public async Task LoadAsync_refuses_an_added_token_listed_under_an_identifier_the_tokenizer_would_not_give_it()
    {
        //Arrange
        var added = Added.ToList();
        added[0] = (20, "<|begin_of_text|>", true, false);
        string tokenizer = TokenizerJsonFixture.Build(Vocabulary, MergePairs, true, added,
            TokenizerJsonFixture.Llama3PreTokenizer());

        //Act
        Func<Task> act = () => LoadAsync(tokenizer, "{\"model_type\": \"llama\", \"vocab_size\": 32}");

        //Assert
        (await act.Should().ThrowAsync<CheckpointFormatException>()).Which.Message
            .Should().Contain("<|begin_of_text|>");
    }

    [Fact]
    public async Task LoadAsync_names_the_llama_3_split_llama_bpe()
        => (await LoadAsync(Tokenizer())).Pre.Should().Be("llama-bpe");

    [Fact]
    public async Task LoadAsync_names_the_gpt_2_byte_level_split_gpt_2()
    {
        //Arrange
        string tokenizer = TokenizerJsonFixture.Build(Vocabulary, MergePairs, true, Added,
            TokenizerJsonFixture.Gpt2PreTokenizer(), ignoreMerges: false);

        //Act
        TokenizerExport export = await LoadAsync(tokenizer);

        //Assert
        export.Pre.Should().Be("gpt-2");
    }

    [Fact]
    public async Task LoadAsync_refuses_a_split_it_does_not_recognise_and_names_the_expression()
    {
        //Arrange
        const string pattern = "(?i:'s|'t)|\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+";
        string tokenizer = TokenizerJsonFixture.Build(Vocabulary, MergePairs, true, Added,
            TokenizerJsonFixture.Llama3PreTokenizer(pattern));

        //Act
        Func<Task> act = () => LoadAsync(tokenizer);

        //Assert
        (await act.Should().ThrowAsync<NotSupportedException>()).Which.Message
            .Should().Contain("\"" + pattern + "\"");
    }

    [Fact]
    public async Task LoadAsync_refuses_the_llama_3_split_without_ignore_merges()
    {
        //Arrange
        string tokenizer = TokenizerJsonFixture.Build(Vocabulary, MergePairs, true, Added,
            TokenizerJsonFixture.Llama3PreTokenizer(), ignoreMerges: null);

        //Act
        Func<Task> act = () => LoadAsync(tokenizer);

        //Assert
        NotSupportedException thrown = (await act.Should().ThrowAsync<NotSupportedException>()).Which;
        thrown.Message.Should().Contain("ignore_merges");
        thrown.Message.Should().Contain(TokenizerJsonFixture.Llama3Regex);
    }

    [Fact]
    public async Task LoadAsync_refuses_the_llama_3_split_when_the_byte_level_step_splits_again()
    {
        //Arrange
        JsonObject pre = TokenizerJsonFixture.Llama3PreTokenizer();
        pre["pretokenizers"][1]["use_regex"] = true;
        string tokenizer = TokenizerJsonFixture.Build(Vocabulary, MergePairs, true, Added, pre);

        //Act
        Func<Task> act = () => LoadAsync(tokenizer);

        //Assert
        (await act.Should().ThrowAsync<NotSupportedException>()).Which.Message
            .Should().Contain(TokenizerJsonFixture.Llama3Regex);
    }

    [Fact]
    public async Task LoadAsync_refuses_a_byte_level_split_that_puts_a_space_in_front()
    {
        //Arrange
        JsonObject pre = TokenizerJsonFixture.Gpt2PreTokenizer();
        pre["add_prefix_space"] = true;
        string tokenizer = TokenizerJsonFixture.Build(Vocabulary, MergePairs, true, Added, pre,
            ignoreMerges: false);

        //Act
        Func<Task> act = () => LoadAsync(tokenizer);

        //Assert
        (await act.Should().ThrowAsync<NotSupportedException>()).Which.Message
            .Should().Contain("add_prefix_space");
    }

    [Fact]
    public async Task LoadAsync_refuses_a_tokenizer_that_normalizes_before_it_splits()
    {
        //Arrange
        string tokenizer = TokenizerJsonFixture.Build(Vocabulary, MergePairs, true, Added,
            TokenizerJsonFixture.Llama3PreTokenizer(), normalizer: new JsonObject { ["type"] = "NFC" });

        //Act
        Func<Task> act = () => LoadAsync(tokenizer);

        //Assert
        (await act.Should().ThrowAsync<NotSupportedException>()).Which.Message.Should().Contain("NFC");
    }

    [Fact]
    public async Task LoadAsync_finds_each_special_token_by_its_content_among_the_added_tokens()
    {
        //Act
        //The model configuration names no identifiers at all, so every one below came out of tokenizer.json.
        TokenizerExport export = await LoadAsync(Tokenizer(), "{\"model_type\": \"llama\", \"vocab_size\": 16}");

        //Assert
        export.SpecialTokenIds.Keys.Should().Equal("bos", "eos", "pad");
        export.SpecialTokenIds["bos"].Should().Be(7L);
        export.SpecialTokenIds["eos"].Should().Be(8L);
        export.SpecialTokenIds["pad"].Should().Be(10L);
    }

    [Fact]
    public async Task LoadAsync_lets_the_model_configuration_fill_only_a_kind_the_tokenizer_left_empty()
    {
        //Act
        TokenizerExport export = await LoadAsync(Tokenizer(),
            "{\"model_type\": \"llama\", \"vocab_size\": 16, \"bos_token_id\": 1, \"unk_token_id\": 2}");

        //Assert
        export.SpecialTokenIds.Keys.Should().Equal("bos", "eos", "pad", "unk");
        export.SpecialTokenIds["bos"].Should().Be(7L);
        export.SpecialTokenIds["unk"].Should().Be(2L);
    }

    [Fact]
    public async Task LoadAsync_reads_the_beginning_of_sequence_flag_out_of_the_post_processor()
    {
        //Arrange
        string tokenizer = TokenizerJsonFixture.Build(Vocabulary, MergePairs, true, Added,
            TokenizerJsonFixture.Llama3PreTokenizer(),
            postProcessor: TokenizerJsonFixture.BosTemplate("<|begin_of_text|>"));

        //Act
        TokenizerExport export = await LoadAsync(tokenizer);

        //Assert
        export.AddSpecialTokens.Keys.Should().Equal("bos", "sep");
        export.AddSpecialTokens["bos"].Should().BeTrue();
        export.AddSpecialTokens["sep"].Should().BeFalse();
    }

    [Fact]
    public async Task LoadAsync_keeps_the_end_of_sequence_token_as_end_of_turn_when_the_template_ends_on_another()
    {
        //Arrange
        string tokenizer = TokenizerJsonFixture.Build(Vocabulary, MergePairs, true, Added,
            TokenizerJsonFixture.Llama3PreTokenizer(),
            postProcessor: TokenizerJsonFixture.BosTemplate("<|begin_of_text|>", "<|end_of_text|>"));

        //Act
        TokenizerExport export = await LoadAsync(tokenizer);

        //Assert
        export.SpecialTokenIds["eos"].Should().Be(13L);
        export.SpecialTokenIds["eot"].Should().Be(8L);
        export.AddSpecialTokens["eos"].Should().BeTrue();
    }

    [Fact]
    public async Task LoadAsync_adds_every_special_token_for_a_roberta_post_processor()
    {
        //Arrange
        var roberta = new JsonObject
        {
            ["type"] = "RobertaProcessing",
            ["sep"] = new JsonArray { "<|eot_id|>", 8 },
            ["cls"] = new JsonArray { "<|begin_of_text|>", 7 },
        };
        string tokenizer = TokenizerJsonFixture.Build(Vocabulary, MergePairs, true, Added,
            TokenizerJsonFixture.Llama3PreTokenizer(), postProcessor: roberta);

        //Act
        TokenizerExport export = await LoadAsync(tokenizer);

        //Assert
        export.AddSpecialTokens["bos"].Should().BeTrue();
        export.AddSpecialTokens["eos"].Should().BeTrue();
        export.AddSpecialTokens["sep"].Should().BeTrue();
        export.SpecialTokenIds["sep"].Should().Be(8L);
    }

    [Fact]
    public async Task LoadAsync_takes_the_chat_template_from_its_own_file()
    {
        //Arrange
        var files = new Dictionary<string, string> { ["chat_template.jinja"] = "{{ bos_token }}" };

        //Act
        TokenizerExport export = await LoadAsync(Tokenizer(), files: files);

        //Assert
        export.ChatTemplate.Should().Be("{{ bos_token }}");
    }

    [Fact]
    public async Task LoadAsync_with_supplied_special_tokens_writes_them_as_control_tokens()
    {
        //Act
        TokenizerExport export = await LoadAsync(Tokenizer(), addedSpecialTokens: new[] { "<custom_token_0>", "ab" });

        //Assert
        export.TokenTypes[9].Should().Be((int)GgufTokenType.Control);
        export.TokenTypes[4].Should().Be((int)GgufTokenType.Control);
    }

    [Fact]
    public async Task LoadAsync_with_a_supplied_token_that_is_not_in_the_vocabulary_names_it()
    {
        //Act
        Func<Task> act = () => LoadAsync(Tokenizer(), addedSpecialTokens: new[] { "<nowhere>" });

        //Assert
        ArgumentException thrown = (await act.Should().ThrowAsync<ArgumentException>()).Which;
        thrown.Message.Should().Contain("<nowhere>");
        thrown.ParamName.Should().Be("options");
    }

    private static string Tokenizer(bool mergesAsPairs = true)
    {
        return TokenizerJsonFixture.Build(Vocabulary, MergePairs, mergesAsPairs, Added,
            TokenizerJsonFixture.Llama3PreTokenizer());
    }

    private static async Task<TokenizerExport> LoadAsync(string tokenizerJson,
        string configJson = "{\"model_type\": \"llama\", \"vocab_size\": 16}",
        IReadOnlyDictionary<string, string> files = null, IReadOnlyList<string> addedSpecialTokens = null)
    {
        using var scratch = new TempScratchDirectory();
        if (files != null)
        {
            foreach (KeyValuePair<string, string> file in files)
            {
                System.IO.File.WriteAllText(scratch.Combine(file.Key), file.Value, new UTF8Encoding(false));
            }
        }

        TokenizerJson tokenizer = TokenizerJson.Parse(Encoding.UTF8.GetBytes(tokenizerJson), "tokenizer.json");
        HuggingFaceConfig config = HuggingFaceConfig.Parse(Encoding.UTF8.GetBytes(configJson), "config.json");
        TokenizerConfig tokenizerConfig = TokenizerConfig.Parse(Encoding.UTF8.GetBytes(
            TokenizerJsonFixture.BuildTokenizerConfig(Added, "<|begin_of_text|>", "<|eot_id|>",
                "<custom_token_1>")), "tokenizer_config.json");
        return await TokenizerJsonBpeTokenizerExport.LoadAsync(scratch.DirectoryPath, tokenizer, config,
            tokenizerConfig, addedSpecialTokens, TestContext.Current.CancellationToken);
    }
}
