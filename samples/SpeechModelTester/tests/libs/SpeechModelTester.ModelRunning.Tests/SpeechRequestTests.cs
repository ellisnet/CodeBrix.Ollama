using System;
using System.Collections.Generic;
using SilverAssertions;
using Xunit;

namespace SpeechModelTester.ModelRunning.Tests;

/// <summary>
/// What a request accepts and refuses. A request that exists is one a synthesizer can act on, so every
/// check happens when it is made.
/// </summary>
public class SpeechRequestTests
{
    /// <summary>Every value is kept as it was given.</summary>
    [Fact]
    public void Constructor_keeps_every_value()
    {
        //Arrange
        var overrides = new Dictionary<string, double> { ["temperature"] = 0.4, ["top_p"] = 0.9 };

        //Act
        var request = new SpeechRequest("Hello <laugh> there.", "A warm voice.", "English", 1234u, overrides);

        //Assert
        request.Text.Should().Be("Hello <laugh> there.");
        request.Voice.Should().Be("A warm voice.");
        request.Language.Should().Be("English");
        request.Seed.Should().Be(1234u);
        request.Generation.Should().HaveCount(2);
        request.Generation["temperature"].Should().Be(0.4);
        request.Generation["top_p"].Should().Be(0.9);
    }

    /// <summary>The overrides are copied, so changing the caller's dictionary afterwards changes nothing.</summary>
    [Fact]
    public void Constructor_copies_the_overrides()
    {
        //Arrange
        var overrides = new Dictionary<string, double> { ["temperature"] = 0.4 };
        var request = new SpeechRequest("Hello.", "A voice.", null, 1u, overrides);

        //Act
        overrides["temperature"] = 2.0;
        overrides["top_p"] = 0.5;

        //Assert
        request.Generation.Should().HaveCount(1);
        request.Generation["temperature"].Should().Be(0.4);
    }

    /// <summary>No overrides, and no language, are both fine and read as empty and nothing.</summary>
    [Fact]
    public void Constructor_reads_missing_overrides_as_empty_and_a_blank_language_as_none()
    {
        //Act
        var request = new SpeechRequest("Hello.", "A voice.", "   ", 0u, null);

        //Assert
        request.Generation.Should().NotBeNull();
        request.Generation.Should().BeEmpty();
        request.Language.Should().BeNull();
    }

    /// <summary>There must be something to say.</summary>
    [Theory]
    [InlineData(null)]
    [InlineData("")]
    [InlineData("   ")]
    public void Constructor_refuses_blank_text(string text)
    {
        //Act
        Action act = () => new SpeechRequest(text, "A voice.", null, 1u, null);

        //Assert
        act.Should().Throw<ArgumentException>();
    }

    /// <summary>Every model this application runs designs its voice from a description, so one is required.</summary>
    [Theory]
    [InlineData(null)]
    [InlineData("")]
    [InlineData("   ")]
    public void Constructor_refuses_a_blank_voice(string voice)
    {
        //Act
        Action act = () => new SpeechRequest("Hello.", voice, null, 1u, null);

        //Assert
        act.Should().Throw<ArgumentException>();
    }

    /// <summary>The seed the native engine reserves to mean "random" would make a run unrepeatable.</summary>
    [Fact]
    public void Constructor_refuses_the_reserved_seed()
    {
        //Act
        Action act = () => new SpeechRequest("Hello.", "A voice.", null, SpeechRequest.ReservedSeed, null);

        //Assert
        act.Should().Throw<ArgumentOutOfRangeException>();
        SpeechRequest.ReservedSeed.Should().Be(uint.MaxValue);
    }

    /// <summary>The largest seed that is not reserved is accepted.</summary>
    [Fact]
    public void Constructor_accepts_the_largest_seed_that_is_not_reserved() =>
        new SpeechRequest("Hello.", "A voice.", null, uint.MaxValue - 1u, null).Seed.Should().Be(4294967294u);

    /// <summary>An override that is not a finite number cannot reach a sampler.</summary>
    [Theory]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    [InlineData(double.NegativeInfinity)]
    public void Constructor_refuses_an_override_that_is_not_finite(double value)
    {
        //Arrange
        var overrides = new Dictionary<string, double> { ["temperature"] = value };

        //Act
        Action act = () => new SpeechRequest("Hello.", "A voice.", null, 1u, overrides);

        //Assert
        act.Should().Throw<ArgumentException>();
    }
}
