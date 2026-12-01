using System;

namespace CodeBrix.Ollama.ModelRunner;

/// <summary>
/// A stream of standard normal numbers - mean nought, variance one - for a decoder that draws noise while it
/// runs: given a seed it is the same stream every time.
/// </summary>
/// <remarks>
/// <para>
/// WHY A SPEECH DRIVER NEEDS IT. Some neural codecs add Gaussian noise inside their decoder at inference time
/// - SNAC's <c>NoiseBlock</c> adds <c>randn(B, 1, T) * conv1x1(x)</c> after every upsampling block - so the
/// same codes decode to slightly different audio on every call. An exported graph takes that noise as an
/// input instead of drawing it, and this is what fills it, from the synthesis's own seed, so that a seed
/// reproduces the waveform and not only the codes.
/// </para>
/// <para>
/// THE ALGORITHM, EXACTLY, so that a seed means one thing for ever. Uniform numbers come from the well-known
/// xoshiro256** generator started from the seed spread out by SplitMix64 - the same few lines the generation
/// drivers in this library each keep a copy of - taking the top 53 bits of each output as a double in [0, 1).
/// Normal numbers come from the Box-Muller transform, two at a time: with <c>u1 = 1 - next()</c> (so it is in
/// (0, 1] and its logarithm is finite) and <c>u2 = next()</c>, the pair is
/// <c>r * cos(2 * pi * u2)</c> then <c>r * sin(2 * pi * u2)</c>, where <c>r = sqrt(-2 * ln(u1))</c>, computed in
/// double precision and rounded to single precision when stored. The two are handed out in that order.
/// </para>
/// <para>
/// IT IS NOT THE PUBLISHER'S. A reference that draws its noise with PyTorch's <c>torch.randn</c> uses a
/// different generator, so no seed here reproduces its waveform sample for sample; the DISTRIBUTION is the
/// same, which is what decides how the audio sounds. The logarithm, square root, sine and cosine are the
/// platform's own, so two operating systems can in principle differ in the last bit of a double; after the
/// rounding to single precision that almost never reaches a stored value. It is not for cryptography.
/// </para>
/// </remarks>
internal sealed class SpeechNoise
{
    private ulong _a;
    private ulong _b;
    private ulong _c;
    private ulong _d;
    private double _spare;
    private bool _hasSpare;

    /// <summary>Starts a stream from a seed.</summary>
    /// <param name="seed">The seed. Every seed gives a different stream, and the same seed the same one.</param>
    internal SpeechNoise(ulong seed)
    {
        ulong state = seed;
        _a = SplitMix64(ref state);
        _b = SplitMix64(ref state);
        _c = SplitMix64(ref state);
        _d = SplitMix64(ref state);

        //A state of all noughts would keep the generator at nought for ever, and only one seed can produce it.
        if ((_a | _b | _c | _d) == 0) _d = 0x9E3779B97F4A7C15UL;
    }

    /// <summary>The next uniform number, at least nought and below one.</summary>
    /// <returns>The number.</returns>
    internal double NextUniform()
    {
        //The top 53 bits are exactly the number of bits a double can hold without rounding.
        return (Next() >> 11) * (1.0 / 9007199254740992.0);
    }

    /// <summary>The next standard normal number.</summary>
    /// <returns>The number.</returns>
    internal double NextGaussian()
    {
        if (_hasSpare)
        {
            _hasSpare = false;
            return _spare;
        }

        double u1 = 1.0 - NextUniform();
        double u2 = NextUniform();
        double radius = Math.Sqrt(-2.0 * Math.Log(u1));
        double angle = 2.0 * Math.PI * u2;

        _spare = radius * Math.Sin(angle);
        _hasSpare = true;
        return radius * Math.Cos(angle);
    }

    /// <summary>Fills an array with the next standard normal numbers, in order.</summary>
    /// <param name="destination">The array.</param>
    internal void Fill(float[] destination)
    {
        if (destination == null) throw new ArgumentNullException(nameof(destination));

        for (int i = 0; i < destination.Length; i++) destination[i] = (float)NextGaussian();
    }

    private ulong Next()
    {
        ulong result = Rotate(_b * 5, 7) * 9;
        ulong t = _b << 17;

        _c ^= _a;
        _d ^= _b;
        _b ^= _c;
        _a ^= _d;
        _c ^= t;
        _d = Rotate(_d, 45);

        return result;
    }

    private static ulong Rotate(ulong value, int count) => (value << count) | (value >> (64 - count));

    private static ulong SplitMix64(ref ulong state)
    {
        state += 0x9E3779B97F4A7C15UL;
        ulong z = state;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9UL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBUL;
        return z ^ (z >> 31);
    }
}
