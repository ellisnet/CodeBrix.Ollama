using System.Collections.Generic;
using SilverAssertions;
using Xunit;

namespace CodeBrix.Ollama.ModelRunner.Tests;

/// <summary>
/// Unpacking Maya1's output into SNAC codes: the slot-to-level map, the modulus, the cut at end-of-speech, the
/// dropped incomplete frame, and the ids that are not audio at all.
/// </summary>
public sealed class Maya1FramesTests
{
    private const int First = Maya1Vocabulary.FirstAudioCode;

    /// <summary>One frame in which every slot is in its own band.</summary>
    private static int[] Frame(int s0, int s1, int s2, int s3, int s4, int s5, int s6) => new[]
    {
        First + s0, First + 4096 + s1, First + 2 * 4096 + s2, First + 3 * 4096 + s3,
        First + 4 * 4096 + s4, First + 5 * 4096 + s5, First + 6 * 4096 + s6,
    };

    /// <summary>Slot 0 is level 0; slots 1 and 4 are level 1; slots 2, 3, 5 and 6 are level 2.</summary>
    [Fact]
    public void Unpack_spreads_each_frame_over_the_three_levels()
    {
        //Arrange
        List<int> tokens = new List<int>();
        tokens.AddRange(Frame(0, 1, 2, 3, 4, 5, 6));
        tokens.AddRange(Frame(4095, 100, 200, 300, 400, 500, 600));

        //Act
        Maya1Frames frames = Maya1Frames.Unpack(tokens);

        //Assert
        frames.FrameCount.Should().Be(2);
        frames.Level0.Should().Equal(0L, 4095L);
        frames.Level1.Should().Equal(1L, 4L, 100L, 400L);
        frames.Level2.Should().Equal(2L, 3L, 5L, 6L, 200L, 300L, 500L, 600L);
        frames.AudioTokens.Should().Be(14);
        frames.DiscardedTokens.Should().Be(0);
        frames.BandMismatches.Should().Be(0);
        frames.Levels.Should().HaveCount(3);
    }

    /// <summary>An incomplete last frame is dropped, and counted as discarded.</summary>
    [Fact]
    public void Unpack_drops_a_trailing_partial_frame()
    {
        //Arrange
        List<int> tokens = new List<int>(Frame(1, 2, 3, 4, 5, 6, 7));
        tokens.AddRange(new[] { First + 9, First + 4096 + 9, First + 2 * 4096 + 9 });

        //Act
        Maya1Frames frames = Maya1Frames.Unpack(tokens);

        //Assert
        frames.FrameCount.Should().Be(1);
        frames.Level0.Should().Equal(1L);
        frames.AudioTokens.Should().Be(7);
        frames.DiscardedTokens.Should().Be(3);
    }

    /// <summary>Everything from the first end-of-speech token on is ignored, however much audio follows it.</summary>
    [Fact]
    public void Unpack_cuts_at_the_first_end_of_speech()
    {
        //Arrange
        List<int> tokens = new List<int>(Frame(1, 2, 3, 4, 5, 6, 7));
        tokens.Add(Maya1Vocabulary.EndOfSpeech);
        tokens.AddRange(Frame(9, 9, 9, 9, 9, 9, 9));

        //Act
        Maya1Frames frames = Maya1Frames.Unpack(tokens);

        //Assert
        frames.FrameCount.Should().Be(1);
        frames.Level0.Should().Equal(1L);
        frames.DiscardedTokens.Should().Be(0);
    }

    /// <summary>
    /// Ids that are not audio codes are dropped silently and frames are counted on what remains, so they do
    /// not break a frame up - which is the reference's behaviour, shift and all.
    /// </summary>
    [Fact]
    public void Unpack_drops_ids_that_are_not_audio_and_counts_frames_on_the_rest()
    {
        //Arrange
        int[] frame = Frame(1, 2, 3, 4, 5, 6, 7);
        List<int> tokens = new List<int>
        {
            Maya1Vocabulary.StartOfSpeech, frame[0], frame[1], 13, frame[2], frame[3],
            Maya1Vocabulary.EndOfText, frame[4], frame[5], 156938, frame[6], Maya1Vocabulary.FirstTag,
        };

        //Act
        Maya1Frames frames = Maya1Frames.Unpack(tokens);

        //Assert
        frames.FrameCount.Should().Be(1);
        frames.Level0.Should().Equal(1L);
        frames.Level1.Should().Equal(2L, 5L);
        frames.Level2.Should().Equal(3L, 4L, 6L, 7L);
        frames.DiscardedTokens.Should().Be(5);
    }

    /// <summary>
    /// The value is the id's offset modulo 4096 in every slot, so a code in another slot's band is folded rather
    /// than rejected - and counted.
    /// </summary>
    [Fact]
    public void Unpack_folds_a_code_from_another_slots_band_and_counts_it()
    {
        //Arrange
        int[] frame = Frame(1, 2, 3, 4, 5, 6, 7);
        frame[0] = First + 6 * 4096 + 77;
        frame[6] = First + 11;

        //Act
        Maya1Frames frames = Maya1Frames.Unpack(frame);

        //Assert
        frames.Level0.Should().Equal(77L);
        frames.Level2[3].Should().Be(11L);
        frames.BandMismatches.Should().Be(2);
    }

    /// <summary>Fewer than seven audio codes make no frame at all, which the driver reports as no audio.</summary>
    [Fact]
    public void Unpack_of_too_few_codes_makes_no_frames()
    {
        //Arrange
        int[] tokens = { First, First + 4096, Maya1Vocabulary.EndOfText };

        //Act
        Maya1Frames frames = Maya1Frames.Unpack(tokens);

        //Assert
        frames.FrameCount.Should().Be(0);
        frames.Level1.Should().BeEmpty();
        frames.Level2.Should().BeEmpty();
        frames.DiscardedTokens.Should().Be(3);
    }

    /// <summary>The first and last audio ids are the ends of the range; one past either is not audio.</summary>
    [Fact]
    public void The_audio_range_is_the_seven_bands_of_4096()
    {
        //Arrange and act and assert
        Maya1Vocabulary.IsAudioCode(128266).Should().BeTrue();
        Maya1Vocabulary.IsAudioCode(156937).Should().BeTrue();
        Maya1Vocabulary.IsAudioCode(128265).Should().BeFalse();
        Maya1Vocabulary.IsAudioCode(156938).Should().BeFalse();
        (Maya1Vocabulary.LastAudioCode - Maya1Vocabulary.FirstAudioCode + 1).Should().Be(7 * 4096);
    }
}
