using System;
using System.Collections.Generic;
using System.Threading;
using System.Threading.Tasks;
using SpeechModelTester.ModelRunning;

namespace SpeechModelTester.Tests;

/// <summary>
/// A WAV writer that writes nothing, records what it was asked to write, and answers the size a 16-bit or
/// 32-bit file of that audio would have.
/// </summary>
internal sealed class FakeAudioFileWriter : IAudioFileWriter
{
    private readonly ManualTimeProvider _time;

    /// <summary>
    /// Creates the writer.
    /// </summary>
    /// <param name="time">The clock writing moves.</param>
    public FakeAudioFileWriter(ManualTimeProvider time)
    {
        _time = time;
    }

    /// <summary>Gets or sets what writing throws, or <see langword="null"/> to succeed.</summary>
    public Exception WriteFailure { get; set; }

    /// <summary>Gets every write, in order.</summary>
    public List<(string Path, AudioSampleFormat Format, SpeechResult Audio)> Writes { get; } =
        new List<(string Path, AudioSampleFormat Format, SpeechResult Audio)>();

    /// <inheritdoc />
    public Task<long> WriteAsync(
        string path,
        SpeechResult audio,
        AudioSampleFormat format,
        CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        _time.Advance(TimeSpan.FromSeconds(0.25));
        if (WriteFailure != null)
        {
            return Task.FromException<long>(WriteFailure);
        }

        Writes.Add((path, format, audio));
        int bytesPerSample = format == AudioSampleFormat.Float32 ? 4 : 2;
        return Task.FromResult(44L + audio.Samples.LongLength * bytesPerSample);
    }
}
