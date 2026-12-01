using System;
using System.Collections.Generic;
using SilverAssertions;
using Xunit;

namespace SpeechModelTester.ModelRunning.Tests;

/// <summary>A model's languages: what a set may hold, and how a name is matched.</summary>
public class SpeechLanguageSetTests
{
    /// <summary>A set needs a model, at least one language, lower-case codes, names, and nothing twice.</summary>
    [Fact]
    public void Constructor_refuses_a_set_it_could_not_match_against()
    {
        //Act
        Action noModel = () => new SpeechLanguageSet(" ", One("en", "English"));
        Action noLanguages = () => new SpeechLanguageSet("m", Array.Empty<KeyValuePair<string, string>>());
        Action upperCode = () => new SpeechLanguageSet("m", One("EN", "English"));
        Action longCode = () => new SpeechLanguageSet("m", One("en-us", "English"));
        Action noName = () => new SpeechLanguageSet("m", One("en", " "));
        Action twice = () => new SpeechLanguageSet("m", new[]
        {
            new KeyValuePair<string, string>("en", "English"),
            new KeyValuePair<string, string>("de", "english")
        });

        //Assert
        noModel.Should().Throw<ArgumentException>();
        noLanguages.Should().Throw<ArgumentException>();
        upperCode.Should().Throw<ArgumentException>().WithMessage("*two or three lower-case letters*");
        longCode.Should().Throw<ArgumentException>();
        noName.Should().Throw<ArgumentException>();
        twice.Should().Throw<ArgumentException>().WithMessage("*listed twice*");
    }

    /// <summary>A name is matched whole: a code inside a longer word is not the code.</summary>
    [Fact]
    public void TryResolve_matches_whole_names_and_primary_subtags_only()
    {
        //Arrange
        var set = new SpeechLanguageSet("m", One("de", "German"));

        //Act and Assert
        set.TryResolve("de-AT", out string region).Should().BeTrue();
        region.Should().Be("de");
        set.TryResolve("Deutsch", out _).Should().BeFalse();
        set.TryResolve("germ", out _).Should().BeFalse();
        set.TryResolve("German ", out string named).Should().BeTrue();
        named.Should().Be("de");
    }

    private static KeyValuePair<string, string>[] One(string code, string name)
    {
        return new[] { new KeyValuePair<string, string>(code, name) };
    }
}
