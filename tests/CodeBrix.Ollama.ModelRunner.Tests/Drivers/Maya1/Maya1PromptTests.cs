using System;
using System.Collections.Generic;
using System.Linq;
using SilverAssertions;
using Xunit;

namespace CodeBrix.Ollama.ModelRunner.Tests;

/// <summary>
/// Maya1's prompt: the text in the middle formatted exactly, the ids around it, and the two departures from
/// the reference - a double quote in the description, and control tokens spelled out in the text.
/// </summary>
/// <remarks>
/// The two vectors are the inference spec's. They were computed by an independent re-implementation of the
/// publisher's tokenizer.json, so here they hold the FRAMING and the FORMATTING to them - the middle's tokens
/// are given back by a stand-in tokenizer that insists on exactly the text the reference would tokenize - and
/// the gated live test in the end-to-end project holds the middle itself to the real GGUF tokenizer.
/// </remarks>
public sealed class Maya1PromptTests
{
    /// <summary>The model card's example description.</summary>
    internal const string CardDescription =
        "Realistic male voice in the 30s age with american accent. Normal pitch, warm timbre, conversational pacing.";

    /// <summary>The model card's example text.</summary>
    internal const string CardText =
        "Hello! This is Maya1 <laugh_harder> the best open source voice AI model with emotions.";

    /// <summary>The spec's first vector: the card's example, 53 ids.</summary>
    internal static readonly int[] CardPrompt =
    {
        128259, 128000, 27, 4789, 429, 13058, 4633, 8762, 7899, 304, 279, 220, 966, 82, 4325, 449, 39542, 30200, 13,
        18944, 9846, 11, 8369, 6935, 21152, 11, 7669, 1697, 83240, 13, 760, 22691, 0, 1115, 374, 51444, 16, 220,
        156952, 279, 1888, 1825, 2592, 7899, 15592, 1646, 449, 21958, 13, 128009, 128260, 128261, 128257,
    };

    /// <summary>The spec's second vector's description.</summary>
    internal const string ShortDescription = "A warm narrator.";

    /// <summary>The spec's second vector's text.</summary>
    internal const string ShortText = "Hi <sigh> ok.";

    /// <summary>The spec's second vector.</summary>
    internal static readonly int[] ShortPrompt =
    {
        128259, 128000, 27, 4789, 429, 32, 8369, 65271, 13, 760, 21694, 220, 156956, 5509, 13, 128009, 128260, 128261,
        128257,
    };

    /// <summary>The middle of a whole prompt: everything between the two opening and the four closing ids.</summary>
    internal static int[] Middle(int[] prompt) => prompt.Skip(2).Take(prompt.Length - 6).ToArray();

    /// <summary>The card's example becomes the spec's 53 ids.</summary>
    [Fact]
    public void The_cards_example_frames_into_the_specs_first_vector()
    {
        //Arrange
        string segment = Maya1Prompt.FormatSegment(CardDescription, CardText);

        //Act
        int[] prompt = Maya1Prompt.Frame(Tokenize(segment, CardDescription, CardText, Middle(CardPrompt)), false);

        //Assert
        prompt.Should().Equal(CardPrompt);
        prompt.Should().HaveCount(53);
    }

    /// <summary>The short example becomes the spec's second vector.</summary>
    [Fact]
    public void The_short_example_frames_into_the_specs_second_vector()
    {
        //Arrange
        string segment = Maya1Prompt.FormatSegment(ShortDescription, ShortText);

        //Act
        int[] prompt = Maya1Prompt.Frame(Tokenize(segment, ShortDescription, ShortText, Middle(ShortPrompt)), false);

        //Assert
        prompt.Should().Equal(ShortPrompt);
    }

    /// <summary>The middle is the description in its attribute, one space, and the text, untouched.</summary>
    [Fact]
    public void FormatSegment_writes_the_reference_wrapper_and_keeps_whitespace()
    {
        //Arrange and act
        string segment = Maya1Prompt.FormatSegment(" a voice ", "  two  spaces ");

        //Assert
        segment.Should().Be("<description=\" a voice \">   two  spaces ");
    }

    /// <summary>A double quote cannot end the description's attribute early; it becomes a single quote.</summary>
    [Fact]
    public void FormatSegment_writes_a_double_quote_in_the_description_as_a_single_quote()
    {
        //Arrange and act
        string segment = Maya1Prompt.FormatSegment("a \"warm\" voice", "She said \"hi\".");

        //Assert
        segment.Should().Be("<description=\"a 'warm' voice\"> She said \"hi\".");
    }

    /// <summary>The prompt opens with the human turn, then the text's own beginning token, and ends with start of speech.</summary>
    [Fact]
    public void Frame_puts_the_reference_ids_around_the_middle()
    {
        //Arrange
        int[] middle = { 10, 20, 30 };

        //Act
        int[] prompt = Maya1Prompt.Frame(middle, false);

        //Assert
        prompt.Should().Equal(128259, 128000, 10, 20, 30, 128009, 128260, 128261, 128257);
    }

    /// <summary>The 2025-2026 sequence has one more beginning token in front of everything.</summary>
    [Fact]
    public void Frame_with_an_extra_bos_puts_it_first()
    {
        //Arrange and act
        int[] prompt = Maya1Prompt.Frame(new[] { 10 }, true);

        //Assert
        prompt.Should().Equal(128000, 128259, 128000, 10, 128009, 128260, 128261, 128257);
    }

    /// <summary>Every expressive tag may appear in the text.</summary>
    [Fact]
    public void Frame_accepts_every_expressive_tag()
    {
        //Arrange
        int[] middle = Enumerable.Range(Maya1Vocabulary.FirstTag, 20).ToArray();

        //Act
        int[] prompt = Maya1Prompt.Frame(middle, false);

        //Assert
        prompt.Should().HaveCount(26);
        Maya1Vocabulary.Tags.Should().HaveCount(20);
        Maya1Vocabulary.Tags[12].Should().Be("<laugh_harder>");
        Maya1Vocabulary.Tags[16].Should().Be("<sigh>");
    }

    /// <summary>
    /// A control token spelled out in the text - end of speech, an audio code, the text's own end-of-turn - is
    /// refused rather than allowed to restructure the prompt.
    /// </summary>
    [Theory]
    [InlineData(128000)]
    [InlineData(128009)]
    [InlineData(128258)]
    [InlineData(128266)]
    [InlineData(156939)]
    public void Frame_refuses_a_control_token_in_the_middle(int token)
    {
        //Arrange
        Action act = () => Maya1Prompt.Frame(new[] { 10, token, 20 }, false, id => "<spelled>");

        //Act and assert
        ArgumentException error = act.Should().Throw<ArgumentException>().Which;
        error.Message.Should().Contain(token.ToString());
        error.Message.Should().Contain("<spelled>");
    }

    /// <summary>An empty middle is refused.</summary>
    [Fact]
    public void Frame_refuses_an_empty_middle()
    {
        //Arrange
        Action act = () => Maya1Prompt.Frame(Array.Empty<int>(), false);

        //Act and assert
        act.Should().Throw<ArgumentException>();
    }

    /// <summary>
    /// A stand-in tokenizer: it hands back the middle's ids only for exactly the text the reference would
    /// tokenize, so a formatting mistake fails the test rather than being hidden by it.
    /// </summary>
    private static IReadOnlyList<int> Tokenize(string segment, string description, string text, int[] middle)
    {
        segment.Should().Be("<description=\"" + description + "\"> " + text);
        return middle;
    }
}
