using System;
using System.IO;
using System.Threading;
using System.Threading.Tasks;
using CodeBrix.Ollama.ModelRunner;

namespace SpeechModelTester.ModelRunning;

/// <summary>
/// Writes generated audio with CodeBrix.Ollama.ModelRunner's own WAV writer, <see cref="WaveFile"/>: this
/// application never encodes audio itself.
/// </summary>
/// <remarks>
/// <see cref="AudioSampleFormat.Pcm16"/> is <see cref="WaveSampleFormat.Pcm16"/> - each sample clamped to
/// [-1, 1], multiplied by 32,767 and rounded, a tie away from zero - and <see cref="AudioSampleFormat.Float32"/>
/// is <see cref="WaveSampleFormat.Float32"/>, every sample exactly as the model wrote it, at twice the size.
/// An existing file is replaced; a write that fails part of the way through leaves no file behind.
/// </remarks>
public sealed class WaveAudioFileWriter : IAudioFileWriter
{
    /// <inheritdoc />
    /// <exception cref="ArgumentOutOfRangeException">The format is not a defined value.</exception>
    public async Task<long> WriteAsync(
        string path,
        SpeechResult audio,
        AudioSampleFormat format,
        CancellationToken cancellationToken = default)
    {
        if (string.IsNullOrWhiteSpace(path))
        {
            throw new ArgumentException("A file path is required.", nameof(path));
        }
        ArgumentNullException.ThrowIfNull(audio);
        WaveSampleFormat waveFormat = ToWaveSampleFormat(format);

        try
        {
            await WaveFile.WriteAsync(path, audio.Samples, audio.SampleRate, audio.ChannelCount, waveFormat, cancellationToken)
                .ConfigureAwait(false);
            return new FileInfo(path).Length;
        }
        catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
        {
            throw;
        }
        catch (Exception exception) when (exception is IOException || exception is UnauthorizedAccessException
            || exception is ArgumentException || exception is NotSupportedException)
        {
            throw new SpeechRunningException(
                "the WAV file " + path + " could not be written: " + exception.Message,
                SpeechRunningFailure.WriteFailed,
                exception);
        }
    }

    /// <summary>
    /// The application's sample format in ModelRunner's terms.
    /// </summary>
    /// <param name="format">The application's format.</param>
    /// <returns>ModelRunner's format.</returns>
    /// <exception cref="ArgumentOutOfRangeException">The format is not a defined value.</exception>
    public static WaveSampleFormat ToWaveSampleFormat(AudioSampleFormat format)
    {
        switch (format)
        {
            case AudioSampleFormat.Pcm16:
                return WaveSampleFormat.Pcm16;
            case AudioSampleFormat.Float32:
                return WaveSampleFormat.Float32;
            default:
                throw new ArgumentOutOfRangeException(nameof(format), format, "Not a WAV sample format.");
        }
    }
}
