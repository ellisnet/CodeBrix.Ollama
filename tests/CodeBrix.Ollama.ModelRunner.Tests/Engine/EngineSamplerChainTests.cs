using SilverAssertions;
using Xunit;

namespace CodeBrix.Ollama.ModelRunner.Tests;

/// <summary>
/// How a repeat window reaches the engine. llama.cpp's <c>llama_sampler_init_penalties</c> clamps a negative
/// window to nought and treats nought as "no penalty" (<c>llama-sampler.cpp</c>, b12891), so -1 - "the whole
/// context" - must be turned into a length before it gets there, or the penalty silently switches off.
/// </summary>
public sealed class EngineSamplerChainTests
{
    /// <summary>-1 is the whole context; a positive window is itself; nought and other negatives are no penalty.</summary>
    [Theory]
    [InlineData(-1, 4096, 4096)]
    [InlineData(-1, 256, 256)]
    [InlineData(64, 4096, 64)]
    [InlineData(1, 4096, 1)]
    [InlineData(0, 4096, 0)]
    [InlineData(-2, 4096, 0)]
    public void PenaltyWindow_turns_minus_one_into_the_context_length(int repeatLastN, int context, int expected)
    {
        //Arrange and act
        int window = EngineSamplerChain.PenaltyWindow(repeatLastN, context);

        //Assert
        window.Should().Be(expected);
    }

    /// <summary>A penalties sampler is added only when it has a window and something to apply.</summary>
    [Fact]
    public void Penalising_needs_a_window_and_a_penalty()
    {
        //Arrange
        SamplingOptions repeat = new SamplingOptions { RepeatPenalty = 1.1f };
        SamplingOptions none = new SamplingOptions { RepeatPenalty = 1.0f };
        SamplingOptions presence = new SamplingOptions { RepeatPenalty = 1.0f, PresencePenalty = 0.5f };

        //Act and assert
        EngineSamplerChain.Penalising(repeat, 4096).Should().BeTrue();
        EngineSamplerChain.Penalising(repeat, 0).Should().BeFalse();
        EngineSamplerChain.Penalising(none, 4096).Should().BeFalse();
        EngineSamplerChain.Penalising(presence, 64).Should().BeTrue();
    }
}
