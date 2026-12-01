namespace CodeBrix.Ollama.ModelRunner;

/// <summary>
/// How a WAV file written by <see cref="WaveFile"/> stores each sample.
/// </summary>
public enum WaveSampleFormat
{
    /// <summary>
    /// 16-bit signed integer PCM (<c>WAVE_FORMAT_PCM</c>, format tag 1): what every player, editor and
    /// operating system reads. Each sample is clamped to [-1, 1], multiplied by 32,767 and rounded to the
    /// nearest integer, a tie going away from zero, so -32,768 is never written. NaN is written as nought.
    /// </summary>
    Pcm16 = 0,

    /// <summary>
    /// 32-bit IEEE float (<c>WAVE_FORMAT_IEEE_FLOAT</c>, format tag 3): every sample written exactly as it was
    /// generated, not clamped and not rounded, at twice the size. The file carries the 18-byte format chunk and
    /// the <c>fact</c> chunk the format requires of a non-PCM file.
    /// </summary>
    Float32 = 1,
}
