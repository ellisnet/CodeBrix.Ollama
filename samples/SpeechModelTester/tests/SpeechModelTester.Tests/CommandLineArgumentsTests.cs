using System;
using SilverAssertions;
using SpeechModelTester.CommandLine;
using Xunit;

namespace SpeechModelTester.Tests;

/// <summary>What the command line accepts: one settings file, --verbose, and --help.</summary>
public class CommandLineArgumentsTests
{
    /// <summary>One path is the settings file.</summary>
    [Fact]
    public void Parse_takes_one_path_as_the_settings_file()
    {
        //Act
        CommandLineArguments parsed = CommandLineArguments.Parse(new[] { "examples/maya1.json" });

        //Assert
        parsed.ShowHelp.Should().BeFalse();
        parsed.Verbose.Should().BeFalse();
        parsed.SettingsPath.Should().Be("examples/maya1.json");
    }

    /// <summary>--verbose may come before or after the path, spelt long or short.</summary>
    [Theory]
    [InlineData("--verbose", "s.json")]
    [InlineData("s.json", "--verbose")]
    [InlineData("-v", "s.json")]
    public void Parse_takes_verbose_anywhere(string first, string second)
    {
        //Act
        CommandLineArguments parsed = CommandLineArguments.Parse(new[] { first, second });

        //Assert
        parsed.Verbose.Should().BeTrue();
        parsed.SettingsPath.Should().Be("s.json");
    }

    /// <summary>Every spelling of help asks for help, and help wins over anything else on the line.</summary>
    [Theory]
    [InlineData("--help")]
    [InlineData("-h")]
    [InlineData("-?")]
    [InlineData("/?")]
    public void Parse_shows_help_whatever_else_is_there(string help)
    {
        //Act
        CommandLineArguments parsed = CommandLineArguments.Parse(new[] { "a.json", help, "b.json", "--bogus" });

        //Assert
        parsed.ShowHelp.Should().BeTrue();
        parsed.SettingsPath.Should().BeNull();
    }

    /// <summary>"--" ends the options, so a file whose name starts with a hyphen can still be named.</summary>
    [Fact]
    public void Parse_takes_a_hyphenated_path_after_a_double_hyphen()
    {
        //Act
        CommandLineArguments parsed = CommandLineArguments.Parse(new[] { "--verbose", "--", "-odd.json" });

        //Assert
        parsed.Verbose.Should().BeTrue();
        parsed.SettingsPath.Should().Be("-odd.json");
    }

    /// <summary>No settings file is a usage error that says so.</summary>
    [Fact]
    public void Parse_refuses_no_settings_file()
    {
        //Act
        Action act = () => CommandLineArguments.Parse(Array.Empty<string>());

        //Assert
        act.Should().Throw<CommandLineException>().Which.Message.Should().Contain("no settings file");
    }

    /// <summary>Two settings files is a usage error that names both.</summary>
    [Fact]
    public void Parse_refuses_two_settings_files()
    {
        //Act
        Action act = () => CommandLineArguments.Parse(new[] { "a.json", "b.json" });

        //Assert
        CommandLineException thrown = act.Should().Throw<CommandLineException>().Which;
        thrown.Message.Should().Contain("exactly one");
        thrown.Message.Should().Contain("a.json, b.json");
    }

    /// <summary>An option the application does not have is a usage error that names it.</summary>
    [Fact]
    public void Parse_refuses_an_unknown_option()
    {
        //Act
        Action act = () => CommandLineArguments.Parse(new[] { "--quiet", "a.json" });

        //Assert
        act.Should().Throw<CommandLineException>().Which.Message.Should().Contain("'--quiet'");
    }
}
