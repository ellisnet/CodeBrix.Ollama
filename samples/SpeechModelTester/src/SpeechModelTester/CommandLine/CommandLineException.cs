using System;

namespace SpeechModelTester.CommandLine;

/// <summary>The command line cannot be used; the message says why, in a sentence fit to show a person.</summary>
internal sealed class CommandLineException : Exception
{
    /// <summary>
    /// Raises the failure.
    /// </summary>
    /// <param name="message">Why the command line cannot be used.</param>
    public CommandLineException(string message)
        : base(message)
    {
    }
}
