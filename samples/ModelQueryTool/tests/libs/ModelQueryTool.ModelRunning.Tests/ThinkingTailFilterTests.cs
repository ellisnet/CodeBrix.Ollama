using System.Collections.Generic;
using System.Text;
using System.Threading.Tasks;
using ModelQueryTool.ModelRunning.Tests.Fakes;
using ModelQueryTool.ModelRunning.Tests.Infrastructure;
using SilverAssertions;
using Xunit;

namespace ModelQueryTool.ModelRunning.Tests;

/// <summary>
/// The filter that drops the stray "cw" Qwen 3.5 writes at the end of its reasoning (the ".c" + "w" token pair
/// standing where a plain period belongs) - and nothing else. See ThinkingTailFilter for why it exists.
/// </summary>
public class ThinkingTailFilterTests
{
    private static string Run(params string[] pieces)
    {
        ThinkingTailFilter filter = new ThinkingTailFilter();
        StringBuilder shown = new StringBuilder();

        foreach (string piece in pieces)
        {
            shown.Append(filter.Push(piece));
        }

        shown.Append(filter.Finish());
        return shown.ToString();
    }

    /// <summary>The exact token sequence seen from Qwen 3.5 35B-A3B: "response" ".c" "w" "\n" (then &lt;/think&gt;).</summary>
    [Fact]
    public void drops_the_stray_cw_token_pair_at_the_end_of_the_reasoning()
    {
        //Act
        string shown = Run("Let's write the", " response", ".c", "w", "\n");

        //Assert
        shown.Should().Be("Let's write the response.\n");
    }

    [Fact]
    public void drops_the_stray_cw_when_it_arrives_in_one_piece()
    {
        //Act
        string shown = Run("or similar variation.cw");

        //Assert
        shown.Should().Be("or similar variation.");
    }

    [Fact]
    public void keeps_whitespace_after_the_stray_cw()
    {
        //Act
        string shown = Run("done", ".c", "w", " \n", "\n");

        //Assert
        shown.Should().Be("done. \n\n");
    }

    [Fact]
    public void leaves_reasoning_that_ends_with_a_plain_period_alone()
    {
        //Act
        string shown = Run("Let's write the response", ".", "\n");

        //Assert
        shown.Should().Be("Let's write the response.\n");
    }

    [Fact]
    public void leaves_dot_cw_in_the_middle_of_the_reasoning_alone()
    {
        //Act
        string shown = Run("Open file", ".c", "w", " and then answer.");

        //Assert
        shown.Should().Be("Open file.cw and then answer.");
    }

    [Fact]
    public void leaves_dot_c_followed_by_other_letters_alone()
    {
        //Act
        string shown = Run("See Program", ".c", "s");

        //Assert
        shown.Should().Be("See Program.cs");
    }

    [Fact]
    public void leaves_cw_without_a_period_in_front_alone()
    {
        //Act
        string shown = Run("the code word cw");

        //Assert
        shown.Should().Be("the code word cw");
    }

    [Fact]
    public void holds_back_only_a_tail_that_could_still_be_the_stray_pair()
    {
        //Arrange
        ThinkingTailFilter filter = new ThinkingTailFilter();

        //Act
        string first = filter.Push("first sentence. second");
        string second = filter.Push(" sentence.c");

        //Assert
        first.Should().Be("first sentence. second");
        second.Should().Be(" sentence");
        filter.IsHolding.Should().Be(true);
        filter.Finish().Should().Be(".c");
        filter.IsHolding.Should().Be(false);
    }

    [Fact]
    public void is_empty_and_reusable_after_finish()
    {
        //Arrange
        ThinkingTailFilter filter = new ThinkingTailFilter();
        filter.Push("one.c");
        filter.Push("w");
        filter.Finish().Should().Be(".");

        //Act
        string shown = filter.Push("two") + filter.Finish();

        //Assert
        shown.Should().Be("two");
        filter.Finish().Should().Be("");
    }

    [Fact]
    public void an_empty_piece_shows_nothing_and_changes_nothing()
    {
        //Arrange
        ThinkingTailFilter filter = new ThinkingTailFilter();

        //Act
        string shown = filter.Push("") + filter.Push(null);

        //Assert
        shown.Should().Be("");
        filter.IsHolding.Should().Be(false);
    }

    /// <summary>Through the host: the stray "cw" is gone from the reasoning and the answer is untouched.</summary>
    [Fact]
    public async Task SendAsync_drops_the_stray_cw_at_the_end_of_the_reasoning()
    {
        //Arrange
        await using ModelHostHarness harness = new ModelHostHarness();
        FakeChatTurn turn = new FakeChatTurn()
            .Thinking("Let's write the response")
            .Thinking(".c")
            .Thinking("w")
            .Thinking("\n")
            .Saying("Hello")
            .Saying(" there.");
        harness.Loader.Prepare = model => model.Script(turn);
        await harness.StartAsync(TestContext.Current.CancellationToken);

        //Act
        List<ChatTurnUpdate> pieces = await harness.SendAsync("hello", TestContext.Current.CancellationToken);

        //Assert
        StringBuilder reasoning = new StringBuilder();
        StringBuilder answer = new StringBuilder();
        bool answerStarted = false;

        foreach (ChatTurnUpdate piece in pieces)
        {
            if (piece.Kind == ChatTurnUpdateKind.Thinking)
            {
                answerStarted.Should().Be(false);
                reasoning.Append(piece.Text);
            }
            else if (piece.Kind == ChatTurnUpdateKind.Content)
            {
                answerStarted = true;
                answer.Append(piece.Text);
            }
        }

        reasoning.ToString().Should().Be("Let's write the response.\n");
        answer.ToString().Should().Be("Hello there.");
        pieces[pieces.Count - 1].Kind.Should().Be(ChatTurnUpdateKind.Completed);
    }

    /// <summary>A turn that never gets to an answer still shows the end of its reasoning.</summary>
    [Fact]
    public async Task SendAsync_releases_the_held_tail_when_the_turn_ends_while_still_reasoning()
    {
        //Arrange
        await using ModelHostHarness harness = new ModelHostHarness();
        FakeChatTurn turn = new FakeChatTurn().Thinking("still thinking").Thinking(".");
        harness.Loader.Prepare = model => model.Script(turn);
        await harness.StartAsync(TestContext.Current.CancellationToken);

        //Act
        List<ChatTurnUpdate> pieces = await harness.SendAsync("hello", TestContext.Current.CancellationToken);

        //Assert
        StringBuilder reasoning = new StringBuilder();

        foreach (ChatTurnUpdate piece in pieces)
        {
            if (piece.Kind == ChatTurnUpdateKind.Thinking)
            {
                reasoning.Append(piece.Text);
            }
        }

        reasoning.ToString().Should().Be("still thinking.");
        pieces[pieces.Count - 1].Kind.Should().Be(ChatTurnUpdateKind.Completed);
    }
}
