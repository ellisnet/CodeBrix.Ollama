using System;
using System.Collections.Generic;
using System.IO;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using SpeechModelTester.ModelManagement;
using SpeechModelTester.ModelRunning;

namespace SpeechModelTester.Tests;

/// <summary>
/// One run of the application against fakes: a folder of the test's own with a settings file and a store
/// folder in it, a manual clock, captured standard output and standard error, and a fake store, runner and
/// WAV writer. Nothing reaches the network and nothing is downloaded or loaded.
/// </summary>
internal sealed class RunHarness : IDisposable
{
    /// <summary>The seed the harness's seed source chooses.</summary>
    public const uint ChosenSeed = 31337u;

    private readonly TempDirectory _folder = new TempDirectory();

    /// <summary>Creates the harness, with a store folder that exists.</summary>
    public RunHarness()
    {
        StoreDirectory = _folder.Combine("store");
        Directory.CreateDirectory(StoreDirectory);
        Workspaces = new FakeWorkspaceFactory(Time);
        Runner = new FakeRunner(Time);
        Writer = new FakeAudioFileWriter(Time);
    }

    /// <summary>Gets the test's own folder.</summary>
    public string FolderPath
    {
        get { return _folder.Path; }
    }

    /// <summary>Gets the store folder, which exists.</summary>
    public string StoreDirectory { get; }

    /// <summary>Gets the clock.</summary>
    public ManualTimeProvider Time { get; } = new ManualTimeProvider();

    /// <summary>Gets what standard output received.</summary>
    public StringWriter Output { get; } = new StringWriter();

    /// <summary>Gets what standard error received.</summary>
    public StringWriter Error { get; } = new StringWriter();

    /// <summary>Gets the fake store.</summary>
    public FakeWorkspaceFactory Workspaces { get; }

    /// <summary>Gets the fake runner.</summary>
    public FakeRunner Runner { get; }

    /// <summary>Gets the fake WAV writer.</summary>
    public FakeAudioFileWriter Writer { get; }

    /// <summary>Gets or sets the registry of loaders, or <see langword="null"/> for the fake runner's.</summary>
    public SpeechSynthesizerRegistry Synthesizers { get; set; }

    /// <summary>Gets or sets the WAV writer, or <see langword="null"/> for the fake one.</summary>
    public IAudioFileWriter AudioWriter { get; set; }

    /// <summary>Gets or sets the store, or <see langword="null"/> for the fake one.</summary>
    public ISpeechModelWorkspaceFactory WorkspaceFactory { get; set; }

    /// <summary>
    /// Settings that are valid as they stand: a model, text, a voice, no download, the store folder and a
    /// relative output path. The caller changes what it is testing.
    /// </summary>
    /// <param name="model">The model.</param>
    /// <returns>The settings, key by key.</returns>
    public Dictionary<string, object> ValidSettings(string model = "maya1")
    {
        return new Dictionary<string, object>
        {
            ["model"] = model,
            ["text"] = "Welcome to the test. <laugh> This is working!",
            ["voice"] = "A warm, middle-aged female voice.",
            ["allowDownload"] = false,
            ["modelStore"] = StoreDirectory,
            ["output"] = "output/test.wav",
            ["seed"] = 1234
        };
    }

    /// <summary>
    /// Writes a settings file into the test's folder.
    /// </summary>
    /// <param name="settings">The settings, key by key.</param>
    /// <param name="fileName">The file's name.</param>
    /// <returns>The file's absolute path.</returns>
    public string WriteSettings(Dictionary<string, object> settings, string fileName = "settings.json")
    {
        return WriteSettingsText(JsonSerializer.Serialize(settings), fileName);
    }

    /// <summary>
    /// Writes a settings file's text into the test's folder.
    /// </summary>
    /// <param name="text">The text.</param>
    /// <param name="fileName">The file's name.</param>
    /// <returns>The file's absolute path.</returns>
    public string WriteSettingsText(string text, string fileName = "settings.json")
    {
        string path = _folder.Combine(fileName);
        File.WriteAllText(path, text);
        return path;
    }

    /// <summary>
    /// Runs the application.
    /// </summary>
    /// <param name="args">The command line.</param>
    /// <returns>The exit code.</returns>
    public Task<int> RunAsync(params string[] args)
    {
        return RunAsync(CancellationToken.None, args);
    }

    /// <summary>
    /// Runs the application with a cancellation token.
    /// </summary>
    /// <param name="cancellationToken">The token Ctrl+C would cancel.</param>
    /// <param name="args">The command line.</param>
    /// <returns>The exit code.</returns>
    public Task<int> RunAsync(CancellationToken cancellationToken, params string[] args)
    {
        var services = new SpeechTesterServices(
            WorkspaceFactory ?? Workspaces,
            Synthesizers ?? Runner.CreateRegistry(),
            AudioWriter ?? Writer,
            Output,
            Error,
            Time,
            () => ChosenSeed);
        return new SpeechTestRun(services).RunAsync(args, cancellationToken);
    }

    /// <summary>Deletes the test's folder.</summary>
    public void Dispose()
    {
        _folder.Dispose();
    }
}
