using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Threading;
using System.Threading.Tasks;
using SpeechModelTester.CommandLine;
using SpeechModelTester.ModelManagement;
using SpeechModelTester.ModelRunning;
using SpeechModelTester.Output;
using SpeechModelTester.Settings;

namespace SpeechModelTester;

/// <summary>
/// One run of the application, from the command line to the exit code: read the settings, make sure the
/// model is in the store, do its one-time setup, load it, generate the speech, write the WAV file and print
/// the summary - and turn every way that can fail into its exit code and a message.
/// </summary>
/// <remarks>
/// This class is the seam between the two libraries: what SpeechModelTester.ModelManagement prepared is
/// handed to SpeechModelTester.ModelRunning here, as plain paths, exactly as an application hands what
/// CodeBrix.Ollama.ModelManager resolved to CodeBrix.Ollama.ModelRunner.
/// </remarks>
internal sealed class SpeechTestRun
{
    /// <summary>How many phases a run has, for the "[n/5]" headings.</summary>
    private const int PhaseCount = 5;

    private readonly SpeechTesterServices _services;

    /// <summary>
    /// Creates a run.
    /// </summary>
    /// <param name="services">Everything the run depends on.</param>
    /// <exception cref="ArgumentNullException">The services are <see langword="null"/>.</exception>
    public SpeechTestRun(SpeechTesterServices services)
    {
        ArgumentNullException.ThrowIfNull(services);
        _services = services;
    }

    /// <summary>
    /// Runs the application.
    /// </summary>
    /// <param name="args">The command line, without the program name.</param>
    /// <param name="cancellationToken">A token that Ctrl+C cancels.</param>
    /// <returns>The exit code; see <see cref="ExitCodes"/>.</returns>
    public async Task<int> RunAsync(IReadOnlyList<string> args, CancellationToken cancellationToken = default)
    {
        CommandLineArguments commandLine;
        try
        {
            commandLine = CommandLineArguments.Parse(args ?? Array.Empty<string>());
        }
        catch (CommandLineException exception)
        {
            WriteError(exception.Message);
            _services.Error.WriteLine(UsageText.HelpHint);
            return ExitCodes.Usage;
        }

        if (commandLine.ShowHelp)
        {
            _services.Output.Write(UsageText.Build());
            return ExitCodes.Success;
        }

        string settingsPath;
        try
        {
            settingsPath = Path.GetFullPath(commandLine.SettingsPath);
        }
        catch (Exception exception) when (exception is ArgumentException || exception is NotSupportedException
            || exception is PathTooLongException)
        {
            WriteError("'" + commandLine.SettingsPath + "' is not a usable path: " + exception.Message);
            return ExitCodes.Usage;
        }

        if (Directory.Exists(settingsPath))
        {
            WriteError("the settings file " + settingsPath + " is a folder, not a file.");
            _services.Error.WriteLine(UsageText.HelpHint);
            return ExitCodes.Usage;
        }
        if (!File.Exists(settingsPath))
        {
            WriteError("the settings file " + settingsPath + " does not exist.");
            _services.Error.WriteLine(UsageText.HelpHint);
            return ExitCodes.Usage;
        }

        try
        {
            SpeechTestSettings settings = SettingsReader.Read(settingsPath);
            return await ExecuteAsync(settings, cancellationToken).ConfigureAwait(false);
        }
        catch (SettingsException exception)
        {
            WriteError(exception.Message);
            return ExitCodes.InvalidSettings;
        }
        catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
        {
            WriteError("cancelled. Anything already downloaded stays in the store, and the next run carries on from there.");
            return ExitCodes.Cancelled;
        }
        catch (ModelManagementException exception)
        {
            int code = ToExitCode(exception.Failure);
            WriteFailure(exception, code, commandLine.Verbose);
            return code;
        }
        catch (SpeechRunningException exception)
        {
            int code = ToExitCode(exception.Failure);
            WriteFailure(exception, code, commandLine.Verbose);
            return code;
        }
        catch (Exception exception)
        {
            WriteFailure(exception, ExitCodes.Unexpected, commandLine.Verbose);
            return ExitCodes.Unexpected;
        }
    }

    /// <summary>
    /// The exit code a failure of the model store ends the run with.
    /// </summary>
    /// <param name="failure">The kind of failure.</param>
    /// <returns>The exit code.</returns>
    internal static int ToExitCode(ModelManagementFailure failure)
    {
        switch (failure)
        {
            case ModelManagementFailure.ModelMissing:
                return ExitCodes.ModelMissing;
            case ModelManagementFailure.DownloadFailed:
                return ExitCodes.DownloadFailed;
            case ModelManagementFailure.SetupNotImplemented:
                return ExitCodes.NotImplemented;
            default:
                return ExitCodes.Unexpected;
        }
    }

    /// <summary>
    /// The exit code a failure of the runner ends the run with.
    /// </summary>
    /// <param name="failure">The kind of failure.</param>
    /// <returns>The exit code.</returns>
    internal static int ToExitCode(SpeechRunningFailure failure)
    {
        switch (failure)
        {
            case SpeechRunningFailure.NotImplemented:
                return ExitCodes.NotImplemented;
            case SpeechRunningFailure.InvalidSetting:
                return ExitCodes.InvalidSettings;
            default:
                return ExitCodes.Unexpected;
        }
    }

    /// <summary>
    /// The run itself, once the settings are known to be good.
    /// </summary>
    /// <param name="settings">The checked settings.</param>
    /// <param name="cancellationToken">A token that Ctrl+C cancels.</param>
    /// <returns><see cref="ExitCodes.Success"/>; every failure is thrown.</returns>
    private async Task<int> ExecuteAsync(SpeechTestSettings settings, CancellationToken cancellationToken)
    {
        TextWriter output = _services.Output;
        TimeProvider time = _services.Time;
        SpeechModelDefinition model = SpeechModelCatalog.Find(settings.Model);

        bool seedWasChosen = !settings.Seed.HasValue;
        uint seed = settings.Seed ?? _services.SeedSource();
        var request = new SpeechRequest(settings.Text, settings.Voice, settings.Language, seed, settings.Generation);

        output.WriteLine("SpeechModelTester: " + model);
        output.WriteLine("  settings     " + settings.SettingsPath);
        output.WriteLine("  model store  " + settings.ModelStore);
        output.WriteLine("  output       " + settings.OutputPath + " as " + SummaryFormatter.DescribeFormat(settings.WavFormat));
        output.WriteLine("  seed         " + seed.ToString(CultureInfo.InvariantCulture)
            + (seedWasChosen ? " (chosen at random)" : " (from the settings file)"));
        if (settings.Language != null && !model.UsesLanguage)
        {
            output.WriteLine("  note: \"" + SettingsReader.LanguageKey + "\" is used only by "
                + SpeechModelCatalog.Qwen3TtsVoiceDesignName + "; " + model.Name + " ignores it.");
        }

        // The overrides are checked before anything is downloaded, converted or loaded: a misspelt override
        // costs a second rather than a download. The synthesizer checks them again when it generates.
        ISpeechSynthesizerLoader loader = _services.Synthesizers.Find(model.Name);
        loader?.CheckRequest(request);

        var timings = new PhaseTimings();
        var printer = new ConsoleProgressPrinter(output, time);

        using ISpeechModelWorkspace workspace = _services.Workspaces.Open(settings.ModelStore);

        WritePhase(1, "acquire", "making sure the original files are in the model store");
        long started = time.GetTimestamp();
        AcquiredModel acquired = await workspace
            .AcquireAsync(model, settings.AllowDownload, printer, cancellationToken)
            .ConfigureAwait(false);
        timings.Acquire = time.GetElapsedTime(started);

        WritePhase(2, "setup", "the one-time conversion, skipped when it has been done");
        started = time.GetTimestamp();
        PreparedModel prepared = await workspace.PrepareAsync(acquired, printer, cancellationToken).ConfigureAwait(false);
        timings.Setup = time.GetElapsedTime(started);

        WritePhase(3, "load", null);
        SpeechModelFiles files = ToSpeechModelFiles(prepared);
        foreach (SpeechModelComponent component in files.Components)
        {
            output.WriteLine("  " + component.Role + "  " + component.Name + " (" + DescribeParts(component) + ")");
        }
        if (loader == null)
        {
            throw new SpeechRunningException(
                "speech generation for " + model.Name + " is not implemented yet",
                SpeechRunningFailure.NotImplemented);
        }
        started = time.GetTimestamp();
        using ISpeechSynthesizer synthesizer = await loader.LoadAsync(files, cancellationToken).ConfigureAwait(false);
        timings.Load = time.GetElapsedTime(started);

        WritePhase(4, "generate", null);
        started = time.GetTimestamp();
        SpeechResult audio = await synthesizer.SynthesizeAsync(request, cancellationToken).ConfigureAwait(false);
        timings.Generate = time.GetElapsedTime(started);
        output.WriteLine("  " + SummaryFormatter.DescribeGeneration(audio));
        string warning = SummaryFormatter.DescribeTruncation(audio.Stats);
        if (warning != null)
        {
            output.WriteLine("  WARNING: " + warning);
        }

        WritePhase(5, "write", settings.OutputPath);
        string outputFolder = Path.GetDirectoryName(settings.OutputPath);
        if (!string.IsNullOrEmpty(outputFolder))
        {
            Directory.CreateDirectory(outputFolder);
        }
        started = time.GetTimestamp();
        long outputBytes = await _services.AudioWriter
            .WriteAsync(settings.OutputPath, audio, settings.WavFormat, cancellationToken)
            .ConfigureAwait(false);
        timings.Write = time.GetElapsedTime(started);

        var summary = new RunSummary
        {
            ModelName = model.Name,
            ModelDescription = model.DisplayName + " by " + model.Publisher,
            Revisions = DescribeRevisions(model),
            TextLength = new StringInfo(settings.Text).LengthInTextElements,
            Language = settings.Language,
            LanguageUsed = audio.Language,
            ModelUsesLanguage = model.UsesLanguage,
            Seed = seed,
            SeedWasChosen = seedWasChosen,
            OutputPath = settings.OutputPath,
            OutputBytes = outputBytes,
            WavFormat = settings.WavFormat,
            SampleRate = audio.SampleRate,
            ChannelCount = audio.ChannelCount,
            AudioDuration = audio.Duration,
            Stats = audio.Stats,
            TokenUnit = KnownSpeechModels.DescribeToken(model.Name),
            DownloadedAny = acquired.DownloadedAny,
            SetupOutcome = prepared.Outcome,
            Timings = timings
        };

        output.WriteLine();
        output.Write(SummaryFormatter.Format(summary));
        return ExitCodes.Success;
    }

    /// <summary>
    /// Hands what the store prepared to the runner as plain paths: every part by its role, a GGUF model by
    /// its weights file and a bundle by its (publisher's name, path) pairs.
    /// </summary>
    /// <param name="prepared">The prepared model.</param>
    /// <returns>The files the runner loads.</returns>
    internal static SpeechModelFiles ToSpeechModelFiles(PreparedModel prepared)
    {
        ArgumentNullException.ThrowIfNull(prepared);

        var components = new List<SpeechModelComponent>(prepared.Components.Count);
        foreach (PreparedComponent component in prepared.Components)
        {
            var files = new List<KeyValuePair<string, string>>(component.Files.Count);
            foreach (StoredFile file in component.Files)
            {
                files.Add(new KeyValuePair<string, string>(file.Name, file.Path));
            }

            components.Add(new SpeechModelComponent(
                component.Role,
                component.StoreName,
                component.Format,
                component.ModelPath,
                files,
                component.ProjectorPaths));
        }

        return new SpeechModelFiles(prepared.Model.Name, components);
    }

    /// <summary>
    /// What one part handed to the runner is made of, for the load phase's listing.
    /// </summary>
    /// <param name="component">The part.</param>
    /// <returns>"GGUF", "GGUF + 1 projector" or "18 files".</returns>
    internal static string DescribeParts(SpeechModelComponent component)
    {
        if (component.ModelPath == null)
        {
            return component.Files.Count.ToString(CultureInfo.InvariantCulture)
                + (component.Files.Count == 1 ? " file" : " files");
        }

        int projectors = component.ProjectorPaths.Count;
        return projectors == 0
            ? "GGUF"
            : "GGUF + " + projectors.ToString(CultureInfo.InvariantCulture) + (projectors == 1 ? " projector" : " projectors");
    }

    /// <summary>
    /// Every repository of a model with its pinned commit, as "repository @ commit".
    /// </summary>
    /// <param name="model">The model.</param>
    /// <returns>One entry per repository.</returns>
    private static IReadOnlyList<string> DescribeRevisions(SpeechModelDefinition model)
    {
        var revisions = new List<string>(model.Repositories.Count);
        foreach (PinnedRepository repository in model.Repositories)
        {
            revisions.Add(repository.Repository + " @ " + repository.Revision);
        }
        return revisions;
    }

    /// <summary>
    /// Writes the heading of one phase.
    /// </summary>
    /// <param name="number">The phase, counted from one.</param>
    /// <param name="name">The phase's name.</param>
    /// <param name="detail">A few words about it, or <see langword="null"/>.</param>
    private void WritePhase(int number, string name, string detail)
    {
        _services.Output.WriteLine(
            "[" + number.ToString(CultureInfo.InvariantCulture) + "/" + PhaseCount.ToString(CultureInfo.InvariantCulture)
                + "] " + name + (detail == null ? string.Empty : " - " + detail));
    }

    /// <summary>
    /// Writes a failure: its message, and for the codes where it helps, the stack trace when asked for or
    /// a hint that it can be.
    /// </summary>
    /// <param name="exception">The failure.</param>
    /// <param name="code">The exit code it ends the run with.</param>
    /// <param name="verbose">Whether the stack trace was asked for.</param>
    private void WriteFailure(Exception exception, int code, bool verbose)
    {
        bool unexpected = code == ExitCodes.Unexpected;
        WriteError((unexpected && !(exception is ModelManagementException) && !(exception is SpeechRunningException)
            ? "unexpected " + exception.GetType().Name + ": "
            : string.Empty) + exception.Message);

        if (code != ExitCodes.Unexpected && code != ExitCodes.DownloadFailed)
        {
            return;
        }

        if (verbose)
        {
            _services.Error.WriteLine(exception.ToString());
        }
        else if (unexpected)
        {
            _services.Error.WriteLine("Run with --verbose for the stack trace.");
        }
    }

    /// <summary>
    /// Writes an error message to standard error.
    /// </summary>
    /// <param name="message">The message.</param>
    private void WriteError(string message)
    {
        _services.Error.WriteLine("error: " + message);
    }
}
