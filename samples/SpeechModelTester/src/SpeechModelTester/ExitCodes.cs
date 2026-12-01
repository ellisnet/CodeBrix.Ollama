using System.Collections.Generic;

namespace SpeechModelTester;

/// <summary>
/// Every exit code the application ends with, in one place. A script that runs it can tell what happened
/// from the code alone; the message on standard error says the rest.
/// </summary>
internal static class ExitCodes
{
    /// <summary>The speech was generated and written, and the summary printed.</summary>
    public const int Success = 0;

    /// <summary>
    /// The command line was wrong: no settings file, more than one, an unknown option, or a settings file
    /// that does not exist.
    /// </summary>
    public const int Usage = 1;

    /// <summary>
    /// The settings file is not valid: not JSON, an unknown or misspelt key, a value of the wrong type, a
    /// required value missing, or a generation override the model does not take or cannot use (checked
    /// before anything is downloaded), or a request the model refused while generating.
    /// </summary>
    public const int InvalidSettings = 2;

    /// <summary>The model needs files that are not in the store, and "allowDownload" is false.</summary>
    public const int ModelMissing = 3;

    /// <summary>
    /// A step this model needs - its one-time setup or its runner - is not written yet (a PendingModelSetup or
    /// a PendingSpeechSynthesizerLoader; every model the application ships has both today).
    /// </summary>
    public const int NotImplemented = 4;

    /// <summary>Downloading the model failed: the network, the Hub, a digest or the disk.</summary>
    public const int DownloadFailed = 5;

    /// <summary>Anything else; the message says what. Run with --verbose for the stack trace.</summary>
    public const int Unexpected = 6;

    /// <summary>The run was cancelled with Ctrl+C (128 + SIGINT, as a shell reports it).</summary>
    public const int Cancelled = 130;

    /// <summary>
    /// Every code with a line that describes it, in numeric order, for the help text.
    /// </summary>
    public static IReadOnlyList<KeyValuePair<int, string>> Descriptions { get; } = new[]
    {
        new KeyValuePair<int, string>(Success, "speech generated, WAV written, summary printed"),
        new KeyValuePair<int, string>(Usage, "usage error: no settings file, more than one, an unknown option, or the file does not exist"),
        new KeyValuePair<int, string>(InvalidSettings, "the settings file is not valid (or a generation override was rejected)"),
        new KeyValuePair<int, string>(ModelMissing, "the model is not in the store and \"allowDownload\" is false"),
        new KeyValuePair<int, string>(NotImplemented, "a step this model needs is not implemented yet"),
        new KeyValuePair<int, string>(DownloadFailed, "downloading the model failed"),
        new KeyValuePair<int, string>(Unexpected, "any other error (add --verbose for the stack trace)"),
        new KeyValuePair<int, string>(Cancelled, "cancelled with Ctrl+C")
    };
}
