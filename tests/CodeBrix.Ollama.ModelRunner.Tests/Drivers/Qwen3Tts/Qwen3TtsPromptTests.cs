using System;
using System.Linq;
using SilverAssertions;
using Xunit;

namespace CodeBrix.Ollama.ModelRunner.Tests;

/// <summary>
/// Qwen3-TTS's talker prompt against the inference spec's layout (section 3.3, the reference's
/// <c>modeling_qwen3_tts.py</c> L2022-2237): the two strings it tokenizes, and every row's text-side and
/// codec-side id, with a language and without, with a voice description and without.
/// </summary>
/// <remarks>
/// The text and description token ids in the middle are stand-ins (the gated live test holds the real GGUF
/// tokenizer to the strings); every id the layout itself adds is the real vocabulary's.
/// </remarks>
public sealed class Qwen3TtsPromptTests
{
    // <|im_start|> assistant \n | Hello . | <|im_end|> \n <|im_start|> assistant \n
    private static readonly int[] TextTokens =
    {
        Qwen3TtsFixtures.ImStart, Qwen3TtsFixtures.Assistant, Qwen3TtsFixtures.Newline,
        9707, 13,
        Qwen3TtsFixtures.ImEnd, Qwen3TtsFixtures.Newline, Qwen3TtsFixtures.ImStart, Qwen3TtsFixtures.Assistant, Qwen3TtsFixtures.Newline,
    };

    // <|im_start|> user \n | A calm voice | <|im_end|> \n
    private static readonly int[] DescriptionTokens =
    {
        Qwen3TtsFixtures.ImStart, Qwen3TtsFixtures.User, Qwen3TtsFixtures.Newline,
        32, 19300, 7743,
        Qwen3TtsFixtures.ImEnd, Qwen3TtsFixtures.Newline,
    };

    private const int None = Qwen3TtsRow.NoCodec;

    /// <summary>The two strings are the reference's <c>_build_assistant_text</c> and <c>_build_instruct_text</c>, character for character.</summary>
    [Fact]
    public void The_strings_are_the_references()
    {
        //Act and assert
        Qwen3TtsPrompt.FormatText("Hello.").Should().Be("<|im_start|>assistant\nHello.<|im_end|>\n<|im_start|>assistant\n");
        Qwen3TtsPrompt.FormatDescription("A calm voice").Should().Be("<|im_start|>user\nA calm voice<|im_end|>\n");
        Qwen3TtsPrompt.FormatText(" spaced  ").Should().Be("<|im_start|>assistant\n spaced  <|im_end|>\n<|im_start|>assistant\n");
    }

    /// <summary>With a description and a language: m + n + 10 rows, exactly the spec's table.</summary>
    [Fact]
    public void A_description_and_a_language_give_the_specs_table()
    {
        //Act
        Qwen3TtsRow[] rows = Qwen3TtsPrompt.Build(DescriptionTokens, TextTokens, Qwen3TtsFixtures.English, Qwen3TtsFixtures.Vocabulary());

        //Assert
        Qwen3TtsRow[] expected =
        {
            // m = 8 description rows, text side only
            new(Qwen3TtsFixtures.ImStart, None), new(Qwen3TtsFixtures.User, None), new(Qwen3TtsFixtures.Newline, None),
            new(32, None), new(19300, None), new(7743, None),
            new(Qwen3TtsFixtures.ImEnd, None), new(Qwen3TtsFixtures.Newline, None),
            // the role
            new(Qwen3TtsFixtures.ImStart, None), new(Qwen3TtsFixtures.Assistant, None), new(Qwen3TtsFixtures.Newline, None),
            // think, think_bos, language, think_eos over tts_pad
            new(151671, 154090), new(151671, 154092), new(151671, 153986), new(151671, 154093),
            // tts_bos over codec_pad
            new(151672, 154084),
            // the text over codec_pad, then tts_eos over codec_pad
            new(9707, 154084), new(13, 154084), new(151673, 154084),
            // tts_pad over codec_bos: the first frame's logits
            new(151671, 154085),
        };

        rows.Should().Equal(expected);
        rows.Length.Should().Be(8 + 2 + 10);
        rows.Length.Should().Be(Qwen3TtsPrompt.RowCount(DescriptionTokens.Length, TextTokens.Length, true));
    }

    /// <summary>With no language: nothink, think_bos, think_eos in place of the four rows, m + n + 9 rows.</summary>
    [Fact]
    public void No_language_gives_the_auto_preamble()
    {
        //Act
        Qwen3TtsRow[] rows = Qwen3TtsPrompt.Build(DescriptionTokens, TextTokens, null, Qwen3TtsFixtures.Vocabulary());

        //Assert
        rows.Length.Should().Be(8 + 2 + 9);
        rows.Length.Should().Be(Qwen3TtsPrompt.RowCount(DescriptionTokens.Length, TextTokens.Length, false));
        rows.Skip(11).Take(4).Should().Equal(
            new Qwen3TtsRow(151671, 154091), new Qwen3TtsRow(151671, 154092), new Qwen3TtsRow(151671, 154093),
            new Qwen3TtsRow(151672, 154084));
        rows[^1].Should().Be(new Qwen3TtsRow(151671, 154085));
        rows.Where(row => row.Codec == Qwen3TtsFixtures.Think).Should().BeEmpty();
    }

    /// <summary>With no description, the prompt starts at the role, and an empty list is no description too.</summary>
    [Fact]
    public void No_description_starts_at_the_role()
    {
        //Act
        Qwen3TtsRow[] none = Qwen3TtsPrompt.Build(null, TextTokens, Qwen3TtsFixtures.German, Qwen3TtsFixtures.Vocabulary());
        Qwen3TtsRow[] empty = Qwen3TtsPrompt.Build(Array.Empty<int>(), TextTokens, Qwen3TtsFixtures.German, Qwen3TtsFixtures.Vocabulary());

        //Assert
        none.Length.Should().Be(2 + 10);
        none.Should().Equal(empty);
        none.Take(3).Should().Equal(
            Qwen3TtsRow.TextOnly(Qwen3TtsFixtures.ImStart), Qwen3TtsRow.TextOnly(Qwen3TtsFixtures.Assistant),
            Qwen3TtsRow.TextOnly(Qwen3TtsFixtures.Newline));
        none[5].Should().Be(new Qwen3TtsRow(151671, Qwen3TtsFixtures.German));
    }

    /// <summary>Exactly the rows before the codec preamble have no codec side; every row after it has one.</summary>
    [Fact]
    public void Only_the_description_and_the_role_have_no_codec_side()
    {
        //Act
        Qwen3TtsRow[] rows = Qwen3TtsPrompt.Build(DescriptionTokens, TextTokens, null, Qwen3TtsFixtures.Vocabulary());

        //Assert
        rows.Take(11).All(row => !row.HasCodec).Should().BeTrue();
        rows.Skip(11).All(row => row.HasCodec).Should().BeTrue();
    }

    /// <summary>The slices are the reference's [0:3] and [3:-5], taken blind: a longer text keeps every token, in order.</summary>
    [Fact]
    public void Every_text_token_becomes_one_row_in_order()
    {
        //Arrange
        int[] body = Enumerable.Range(1000, 37).ToArray();
        int[] text = TextTokens.Take(3).Concat(body).Concat(TextTokens.Skip(5)).ToArray();

        //Act
        Qwen3TtsRow[] rows = Qwen3TtsPrompt.Build(null, text, null, Qwen3TtsFixtures.Vocabulary());

        //Assert
        rows.Skip(3 + 3 + 1).Take(body.Length).Select(row => row.Text).Should().Equal(body);
        rows.Skip(3 + 3 + 1).Take(body.Length).All(row => row.Codec == Qwen3TtsFixtures.CodecPad).Should().BeTrue();
        rows.Length.Should().Be(body.Length + 9);
    }

    /// <summary>Text that tokenized to nothing between the role and the trailer has nothing to speak.</summary>
    [Fact]
    public void An_empty_text_is_refused()
    {
        //Arrange
        int[] text = TextTokens.Take(3).Concat(TextTokens.Skip(5)).ToArray();

        //Act
        Action act = () => Qwen3TtsPrompt.Build(null, text, null, Qwen3TtsFixtures.Vocabulary());

        //Assert
        act.Should().Throw<ArgumentException>().Which.ParamName.Should().Be(nameof(SpeechRequest.Text));
    }

    /// <summary>An added token spelled out in the text is refused and named; one in the description likewise.</summary>
    [Fact]
    public void An_added_token_in_the_text_or_the_description_is_refused()
    {
        //Arrange
        int[] text = (int[])TextTokens.Clone();
        text[3] = Qwen3TtsFixtures.ImEnd;
        int[] description = (int[])DescriptionTokens.Clone();
        description[4] = Qwen3TtsFixtures.CodecEos;

        //Act
        Action inText = () => Qwen3TtsPrompt.Build(null, text, null, Qwen3TtsFixtures.Vocabulary(), _ => "<|im_end|>");
        Action inDescription = () => Qwen3TtsPrompt.Build(description, TextTokens, null, Qwen3TtsFixtures.Vocabulary());

        //Assert
        ArgumentException textError = inText.Should().Throw<ArgumentException>().Which;
        textError.ParamName.Should().Be(nameof(SpeechRequest.Text));
        textError.Message.Should().Contain("<|im_end|>");
        textError.Message.Should().Contain(Qwen3TtsFixtures.ImEnd.ToString());
        inDescription.Should().Throw<ArgumentException>().Which.ParamName.Should().Be(nameof(SpeechRequest.VoiceDescription));
    }

    /// <summary>The highest ordinary text token is accepted; the first added token is not.</summary>
    [Fact]
    public void The_refusal_starts_at_the_first_added_token()
    {
        //Arrange
        int[] ordinary = (int[])TextTokens.Clone();
        ordinary[3] = Qwen3TtsFixtures.EndOfText - 1;
        int[] added = (int[])TextTokens.Clone();
        added[3] = Qwen3TtsFixtures.EndOfText;

        //Act
        Action accept = () => Qwen3TtsPrompt.Build(null, ordinary, null, Qwen3TtsFixtures.Vocabulary());
        Action refuse = () => Qwen3TtsPrompt.Build(null, added, null, Qwen3TtsFixtures.Vocabulary());

        //Assert
        accept.Should().NotThrow();
        refuse.Should().Throw<ArgumentException>();
    }
}
