using System;
using System.IO;
using System.Threading;
using System.Threading.Tasks;

namespace CodeBrix.Ollama.ModelRunner;

/// <summary>
/// WAV files: turns generated audio - float samples, a sample rate and a channel count - into the bytes of
/// one, in memory, onto a stream or into a file.
/// </summary>
/// <remarks>
/// <para>
/// IT NEEDS NOTHING INSTALLED and it is written from the published RIFF format, little-endian throughout. The
/// caller chooses how the samples are stored: <see cref="WaveSampleFormat.Pcm16"/>, which every player reads,
/// or <see cref="WaveSampleFormat.Float32"/>, which keeps every sample exactly as it was generated. A speech
/// model's decoder writes mono audio at 24,000 or 48,000 samples a second; nothing here assumes either.
/// </para>
/// <para>
/// THE SAMPLES ARE INTERLEAVED when there is more than one channel - the first sample of every channel, then
/// the second of every channel, and so on - and their count must be a whole number of frames. A sample is
/// nominally in [-1, 1]: 16-bit PCM clamps to that range, multiplies by 32,767 and rounds to the nearest
/// integer with a tie going away from zero (so -32,768 is never written, and NaN is written as nought); float
/// writes the value untouched, outside that range included, and leaves clipping to whatever plays it.
/// </para>
/// <para>
/// WRITING TO MEMORY IS PURE and synchronous; the two methods that write to a STREAM or a FILE are
/// asynchronous, because they are the ones that do I/O. A file larger than 4 GiB cannot be described by a
/// RIFF header and is refused rather than written with a size that wraps round; an in-memory file is also
/// limited to what one array can hold, about 2 GB.
/// </para>
/// </remarks>
public static class WaveFile
{
    /// <summary>Writes audio out as the bytes of a WAV file.</summary>
    /// <param name="samples">The samples, interleaved when there is more than one channel.</param>
    /// <param name="sampleRate">The sample frames per second, for example 24,000 or 48,000.</param>
    /// <param name="channels">How many channels the samples are interleaved over; 1 for mono.</param>
    /// <param name="format">How each sample is stored.</param>
    /// <returns>The file's bytes, ready to be saved or played.</returns>
    /// <exception cref="ArgumentOutOfRangeException">
    /// <paramref name="format"/> is not a defined value, or <paramref name="channels"/> or
    /// <paramref name="sampleRate"/> is outside what a WAV file can describe.
    /// </exception>
    /// <exception cref="ArgumentException">
    /// The samples are not a whole number of frames, are more than a RIFF file can hold, or make a file larger
    /// than an array can hold.
    /// </exception>
    public static byte[] Write(ReadOnlySpan<float> samples, int sampleRate, int channels, WaveSampleFormat format) =>
        WaveFileWriter.Write(samples, sampleRate, channels, format);

    /// <summary>Writes audio as a WAV file onto a stream, converting it a block at a time.</summary>
    /// <param name="stream">The stream, positioned where the file is to start. It is left open.</param>
    /// <param name="samples">The samples, interleaved when there is more than one channel.</param>
    /// <param name="sampleRate">The sample frames per second, for example 24,000 or 48,000.</param>
    /// <param name="channels">How many channels the samples are interleaved over; 1 for mono.</param>
    /// <param name="format">How each sample is stored.</param>
    /// <param name="cancellationToken">A token to cancel the write.</param>
    /// <returns>A task that completes when the last byte has been written to the stream.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="stream"/> is <see langword="null"/>.</exception>
    /// <exception cref="ArgumentException">
    /// The stream cannot be written to, or the samples are not a whole number of frames or are more than a
    /// RIFF file can hold.
    /// </exception>
    /// <exception cref="ArgumentOutOfRangeException">
    /// <paramref name="format"/> is not a defined value, or <paramref name="channels"/> or
    /// <paramref name="sampleRate"/> is outside what a WAV file can describe.
    /// </exception>
    public static async Task WriteAsync(
        Stream stream, ReadOnlyMemory<float> samples, int sampleRate, int channels, WaveSampleFormat format,
        CancellationToken cancellationToken = default)
    {
        if (stream == null) throw new ArgumentNullException(nameof(stream));
        if (!stream.CanWrite) throw new ArgumentException("The stream cannot be written to.", nameof(stream));

        WaveFileWriter.Validate(samples.Length, sampleRate, channels, format);
        await WaveFileWriter.WriteAsync(stream, samples, sampleRate, channels, format, cancellationToken)
            .ConfigureAwait(false);
    }

    /// <summary>Saves audio as a WAV file.</summary>
    /// <param name="path">Where to write it. An existing file is replaced.</param>
    /// <param name="samples">The samples, interleaved when there is more than one channel.</param>
    /// <param name="sampleRate">The sample frames per second, for example 24,000 or 48,000.</param>
    /// <param name="channels">How many channels the samples are interleaved over; 1 for mono.</param>
    /// <param name="format">How each sample is stored.</param>
    /// <param name="cancellationToken">A token to cancel the write.</param>
    /// <returns>A task that completes when the file is on disk.</returns>
    /// <exception cref="ArgumentException">
    /// <paramref name="path"/> is not set, or the samples are not a whole number of frames or are more than a
    /// RIFF file can hold.
    /// </exception>
    /// <exception cref="ArgumentOutOfRangeException">
    /// <paramref name="format"/> is not a defined value, or <paramref name="channels"/> or
    /// <paramref name="sampleRate"/> is outside what a WAV file can describe.
    /// </exception>
    /// <remarks>
    /// The arguments are checked before the file is opened, so a call that is refused leaves an existing file
    /// at <paramref name="path"/> untouched. A write that fails or is cancelled part of the way through deletes
    /// what it had written rather than leave a file whose header promises samples it does not hold.
    /// </remarks>
    public static async Task WriteAsync(
        string path, ReadOnlyMemory<float> samples, int sampleRate, int channels, WaveSampleFormat format,
        CancellationToken cancellationToken = default)
    {
        if (string.IsNullOrWhiteSpace(path))
        {
            throw new ArgumentException("A file path is required.", nameof(path));
        }

        WaveFileWriter.Validate(samples.Length, sampleRate, channels, format);

        // A file that cannot be opened is not this call's to delete, so only what happens after the open is
        // undone on failure.
        FileStream file = new FileStream(
            path, FileMode.Create, FileAccess.Write, FileShare.None, 64 * 1024, FileOptions.Asynchronous);
        try
        {
            await using (file.ConfigureAwait(false))
            {
                await WaveFileWriter.WriteAsync(file, samples, sampleRate, channels, format, cancellationToken)
                    .ConfigureAwait(false);
                await file.FlushAsync(cancellationToken).ConfigureAwait(false);
            }
        }
        catch
        {
            TryDelete(path);
            throw;
        }
    }

    private static void TryDelete(string path)
    {
        try
        {
            File.Delete(path);
        }
        catch (IOException)
        {
        }
        catch (UnauthorizedAccessException)
        {
        }
    }
}
