using System;
using System.Threading;
using System.Threading.Tasks;

namespace SpeechModelTester.ModelRunning;

/// <summary>
/// Writes generated audio to a file. This is a seam of its own so that the encoder is ModelRunner's WAV
/// writer (<see cref="WaveAudioFileWriter"/>) and not one of this application's: the application never
/// encodes audio itself. A test puts a fake here.
/// </summary>
public interface IAudioFileWriter
{
    /// <summary>
    /// Writes audio to a WAV file, replacing any file already at the path. The folder must exist.
    /// </summary>
    /// <param name="path">The absolute path of the file.</param>
    /// <param name="audio">The audio.</param>
    /// <param name="format">How the samples are stored.</param>
    /// <param name="cancellationToken">A token that cancels the write.</param>
    /// <returns>The size of the file written, in bytes.</returns>
    /// <exception cref="SpeechRunningException">
    /// <see cref="SpeechRunningFailure.WriteFailed"/> when the file could not be written.
    /// </exception>
    /// <exception cref="OperationCanceledException">The write was cancelled.</exception>
    Task<long> WriteAsync(
        string path,
        SpeechResult audio,
        AudioSampleFormat format,
        CancellationToken cancellationToken = default);
}
