using System;
using SilverAssertions;
using Xunit;

namespace CodeBrix.Ollama.ModelRunner.Tests;

/// <summary>
/// The seeded normal noise a codec's decoder is fed: the same seed gives the same stream for ever, different
/// seeds give different streams, and the stream really is standard normal.
/// </summary>
/// <remarks>
/// The pinned values were computed independently of this library, by a few lines of Python's standard library
/// implementing the algorithm the class documents - SplitMix64, xoshiro256**, the top 53 bits, Box-Muller with
/// <c>u1 = 1 - next()</c>, cosine then sine - and rounded to single precision. A change to the stream breaks
/// them, which is the point: a seed is promised to mean one thing.
/// </remarks>
public sealed class SpeechNoiseTests
{
    /// <summary>Seed 0's first six values.</summary>
    [Fact]
    public void Seed_0_draws_the_pinned_values()
    {
        //Arrange
        SpeechNoise noise = new SpeechNoise(0);
        float[] values = new float[6];

        //Act
        noise.Fill(values);

        //Assert
        values.Should().Equal(
            -0.018964990973472595f, -1.355930209159851f, -0.4037210941314697f,
            0.2333509773015976f, 1.6251100301742554f, -0.002568686380982399f);
    }

    /// <summary>Seed 1234's first six values.</summary>
    [Fact]
    public void Seed_1234_draws_the_pinned_values()
    {
        //Arrange
        SpeechNoise noise = new SpeechNoise(1234);
        float[] values = new float[6];

        //Act
        noise.Fill(values);

        //Assert
        values.Should().Equal(
            0.1682971864938736f, -0.25491863489151f, 1.0508723258972168f,
            -1.1152808666229248f, 0.3622084856033325f, -0.2864830493927002f);
    }

    /// <summary>The uniform numbers underneath are xoshiro256**'s top 53 bits.</summary>
    [Fact]
    public void The_uniform_stream_is_the_documented_generator()
    {
        //Arrange
        SpeechNoise noise = new SpeechNoise(42);

        //Act
        double first = noise.NextUniform();
        double second = noise.NextUniform();
        double third = noise.NextUniform();

        //Assert
        first.Should().Be(0.08386297105988216);
        second.Should().Be(0.3789802506626686);
        third.Should().Be(0.6800434110281394);
    }

    /// <summary>Filling in two pieces gives what filling in one does: the stream does not restart.</summary>
    [Fact]
    public void Filling_in_pieces_continues_the_stream()
    {
        //Arrange
        float[] whole = new float[11];
        new SpeechNoise(7).Fill(whole);

        SpeechNoise pieces = new SpeechNoise(7);
        float[] first = new float[5];
        float[] second = new float[6];

        //Act
        pieces.Fill(first);
        pieces.Fill(second);

        //Assert
        first.Should().Equal(whole[0..5]);
        second.Should().Equal(whole[5..11]);
    }

    /// <summary>Different seeds give different streams.</summary>
    [Fact]
    public void Different_seeds_give_different_streams()
    {
        //Arrange
        float[] a = new float[64];
        float[] b = new float[64];

        //Act
        new SpeechNoise(1).Fill(a);
        new SpeechNoise(2).Fill(b);

        //Assert
        a.Should().NotEqual(b);
    }

    /// <summary>Over a large draw the mean is nought, the variance one, and the tails what a normal's are.</summary>
    [Fact]
    public void The_stream_is_standard_normal()
    {
        //Arrange
        const int count = 400_000;
        float[] values = new float[count];
        new SpeechNoise(99).Fill(values);

        //Act
        double sum = 0;
        double squares = 0;
        int beyondTwo = 0;
        foreach (float value in values)
        {
            sum += value;
            squares += (double)value * value;
            if (Math.Abs(value) > 2.0) beyondTwo++;
        }

        double mean = sum / count;
        double variance = squares / count - mean * mean;
        double tail = (double)beyondTwo / count;

        //Assert
        mean.Should().BeApproximately(0.0, 0.01);
        variance.Should().BeApproximately(1.0, 0.01);
        tail.Should().BeApproximately(0.0455, 0.002);
    }
}
