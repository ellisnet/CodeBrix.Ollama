namespace CodeBrix.Ollama.ModelRunner;

/// <summary>
/// What <see cref="WaveFileReader"/> found in a WAV file: how its samples are stored, at what rate, over how
/// many channels, and the samples themselves.
/// </summary>
internal sealed class WaveFileContents
{
    /// <summary>Creates the contents.</summary>
    /// <param name="format">How the samples are stored.</param>
    /// <param name="sampleRate">The sample frames per second.</param>
    /// <param name="channels">The channels.</param>
    /// <param name="factFrames">The frame count the <c>fact</c> chunk states, or -1 when there is none.</param>
    /// <param name="samples">The samples, interleaved, as floats.</param>
    internal WaveFileContents(
        WaveSampleFormat format, int sampleRate, int channels, long factFrames, float[] samples)
    {
        Format = format;
        SampleRate = sampleRate;
        Channels = channels;
        FactFrames = factFrames;
        Samples = samples;
    }

    /// <summary>How the samples are stored.</summary>
    internal WaveSampleFormat Format { get; }

    /// <summary>The sample frames per second.</summary>
    internal int SampleRate { get; }

    /// <summary>The channels.</summary>
    internal int Channels { get; }

    /// <summary>The frame count the <c>fact</c> chunk states, or -1 when the file has none.</summary>
    internal long FactFrames { get; }

    /// <summary>
    /// The samples, interleaved: a float file's exactly as stored, and a 16-bit file's each divided by 32,767,
    /// which is the inverse of how <see cref="WaveFileWriter"/> scales them.
    /// </summary>
    internal float[] Samples { get; }
}
