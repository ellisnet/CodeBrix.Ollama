using System;
using System.IO;
using SpeechModelTester.ModelManagement;
using SpeechModelTester.ModelRunning;

namespace SpeechModelTester;

/// <summary>
/// Everything a run depends on, in one place: the model store, the runners, the WAV writer, the two
/// console streams, the clock and the source of random seeds. <see cref="CreateDefault"/> is the real
/// application; a test puts fakes in their place.
/// </summary>
internal sealed class SpeechTesterServices
{
    /// <summary>
    /// Assembles a set of services.
    /// </summary>
    /// <param name="workspaces">Opens a model store over a folder.</param>
    /// <param name="synthesizers">Which loader loads which model.</param>
    /// <param name="audioWriter">Writes the WAV file.</param>
    /// <param name="output">Where progress and the summary go.</param>
    /// <param name="error">Where errors go.</param>
    /// <param name="time">The clock phases and progress are measured on.</param>
    /// <param name="seedSource">Chooses a seed when the settings file names none; never the reserved one.</param>
    /// <exception cref="ArgumentNullException">An argument is <see langword="null"/>.</exception>
    public SpeechTesterServices(
        ISpeechModelWorkspaceFactory workspaces,
        SpeechSynthesizerRegistry synthesizers,
        IAudioFileWriter audioWriter,
        TextWriter output,
        TextWriter error,
        TimeProvider time,
        Func<uint> seedSource)
    {
        ArgumentNullException.ThrowIfNull(workspaces);
        ArgumentNullException.ThrowIfNull(synthesizers);
        ArgumentNullException.ThrowIfNull(audioWriter);
        ArgumentNullException.ThrowIfNull(output);
        ArgumentNullException.ThrowIfNull(error);
        ArgumentNullException.ThrowIfNull(time);
        ArgumentNullException.ThrowIfNull(seedSource);

        Workspaces = workspaces;
        Synthesizers = synthesizers;
        AudioWriter = audioWriter;
        Output = output;
        Error = error;
        Time = time;
        SeedSource = seedSource;
    }

    /// <summary>Gets what opens a model store over a folder.</summary>
    public ISpeechModelWorkspaceFactory Workspaces { get; }

    /// <summary>Gets which loader loads which model.</summary>
    public SpeechSynthesizerRegistry Synthesizers { get; }

    /// <summary>Gets what writes the WAV file.</summary>
    public IAudioFileWriter AudioWriter { get; }

    /// <summary>Gets where progress and the summary go.</summary>
    public TextWriter Output { get; }

    /// <summary>Gets where errors go.</summary>
    public TextWriter Error { get; }

    /// <summary>Gets the clock phases and progress are measured on.</summary>
    public TimeProvider Time { get; }

    /// <summary>Gets what chooses a seed when the settings file names none.</summary>
    public Func<uint> SeedSource { get; }

    /// <summary>
    /// The real application: the model store in the folder the settings name, the runners and the WAV
    /// writer the application ships, the console, the system clock and a random seed.
    /// </summary>
    /// <returns>The services.</returns>
    public static SpeechTesterServices CreateDefault()
    {
        return new SpeechTesterServices(
            new SpeechModelWorkspaceFactory(),
            SpeechSynthesizerRegistry.CreateDefault(),
            new WaveAudioFileWriter(),
            Console.Out,
            Console.Error,
            TimeProvider.System,
            ChooseRandomSeed);
    }

    /// <summary>
    /// A random seed from the whole range a settings file may hold, which leaves out the one the native
    /// engine reserves.
    /// </summary>
    /// <returns>The seed.</returns>
    internal static uint ChooseRandomSeed()
    {
        return (uint)Random.Shared.NextInt64(0L, SpeechRequest.ReservedSeed);
    }
}
