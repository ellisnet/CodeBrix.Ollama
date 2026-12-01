using System;
using System.Collections.Generic;

namespace SpeechModelTester.CommandLine;

/// <summary>
/// What the command line asked for: help, or one settings file, with or without the stack trace of an
/// unexpected error.
/// </summary>
/// <remarks>
/// <code>
/// SpeechModelTester [--verbose] &lt;path-to-settings.json&gt;
/// SpeechModelTester --help
/// </code>
/// Options may come before or after the path. "--" ends the options, for a path that starts with a hyphen.
/// </remarks>
internal sealed class CommandLineArguments
{
    /// <summary>The spellings that ask for help.</summary>
    private static readonly string[] HelpOptions = { "--help", "-h", "-?", "/?" };

    /// <summary>The spellings that ask for the stack trace of an unexpected error.</summary>
    private static readonly string[] VerboseOptions = { "--verbose", "-v" };

    /// <summary>
    /// Records what was asked for.
    /// </summary>
    /// <param name="showHelp">Whether help was asked for.</param>
    /// <param name="verbose">Whether the stack trace of an unexpected error was asked for.</param>
    /// <param name="settingsPath">The settings file as it was typed, or <see langword="null"/> with help.</param>
    private CommandLineArguments(bool showHelp, bool verbose, string settingsPath)
    {
        ShowHelp = showHelp;
        Verbose = verbose;
        SettingsPath = settingsPath;
    }

    /// <summary>Gets whether help was asked for. Help wins over everything else on the line.</summary>
    public bool ShowHelp { get; }

    /// <summary>Gets whether the stack trace of an unexpected error was asked for.</summary>
    public bool Verbose { get; }

    /// <summary>Gets the settings file as it was typed, or <see langword="null"/> when help was asked for.</summary>
    public string SettingsPath { get; }

    /// <summary>
    /// Reads a command line.
    /// </summary>
    /// <param name="args">The arguments, without the program name.</param>
    /// <returns>What was asked for.</returns>
    /// <exception cref="CommandLineException">
    /// No settings file was given, more than one was, or an option is not one this application has.
    /// </exception>
    public static CommandLineArguments Parse(IReadOnlyList<string> args)
    {
        ArgumentNullException.ThrowIfNull(args);

        bool help = false;
        bool verbose = false;
        bool optionsEnded = false;
        var paths = new List<string>();
        string unknownOption = null;

        foreach (string argument in args)
        {
            if (argument == null)
            {
                continue;
            }

            if (!optionsEnded && IsOneOf(argument, HelpOptions))
            {
                help = true;
            }
            else if (!optionsEnded && IsOneOf(argument, VerboseOptions))
            {
                verbose = true;
            }
            else if (!optionsEnded && argument == "--")
            {
                optionsEnded = true;
            }
            else if (!optionsEnded && argument.Length > 1 && argument[0] == '-')
            {
                unknownOption ??= argument;
            }
            else
            {
                paths.Add(argument);
            }
        }

        if (help)
        {
            return new CommandLineArguments(true, verbose, null);
        }
        if (unknownOption != null)
        {
            throw new CommandLineException(
                "'" + unknownOption + "' is not an option of this application; the options are --help and --verbose.");
        }
        if (paths.Count == 0)
        {
            throw new CommandLineException("no settings file was given.");
        }
        if (paths.Count > 1)
        {
            throw new CommandLineException(
                "exactly one settings file is expected, but " + paths.Count + " were given: "
                    + string.Join(", ", paths) + ".");
        }
        if (string.IsNullOrWhiteSpace(paths[0]))
        {
            throw new CommandLineException("the settings file path is blank.");
        }

        return new CommandLineArguments(false, verbose, paths[0]);
    }

    /// <summary>
    /// Whether an argument is one of a set of spellings, exactly.
    /// </summary>
    /// <param name="argument">The argument.</param>
    /// <param name="spellings">The spellings.</param>
    /// <returns><see langword="true"/> when it is one of them.</returns>
    private static bool IsOneOf(string argument, string[] spellings)
    {
        foreach (string spelling in spellings)
        {
            if (string.Equals(argument, spelling, StringComparison.Ordinal))
            {
                return true;
            }
        }
        return false;
    }
}
