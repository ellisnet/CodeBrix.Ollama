using System;

namespace CodeBrix.Ollama.ModelManager; //was previously: src/voxcpm/modules/minicpm4/model.py@300e4260 (MiniCPMLongRoPE), src/voxcpm/modules/locdit/local_dit_v2.py@300e4260 (SinusoidalPosEmb);

/// <summary>
/// The constant tables the VoxCPM2 graphs carry instead of computing them on every call: the cosine and sine caches
/// of MiniCPM's LongRoPE, and the frequencies of the diffusion transformer's sinusoidal time embedding.
/// </summary>
/// <remarks>
/// <para>
/// LONGROPE, as <c>MiniCPMLongRoPE._set_cos_sin_cache</c> builds it in single precision:
/// <c>inv_freq[i] = 1 / theta^(2i / dim)</c>; <c>freqs[p, i] = (p * (1 / factor[i])) * inv_freq[i]</c>, the
/// factors being the short ones unless the cache is longer than the original length; the cache is
/// <c>cos(concat(freqs, freqs)) * scaling_factor</c> and the same with <c>sin</c>, with
/// <c>scaling_factor = sqrt(1 + ln(max / original) / ln(original))</c>. The tables written here are HALF a head
/// wide - <c>[positions, dim / 2]</c> - because the two halves of <c>concat(freqs, freqs)</c> are the same, and
/// that is the layout <c>GroupQueryAttention</c>'s caches take: it pairs value <c>i</c> with value
/// <c>i + dim / 2</c> (not interleaved), which is the publisher's <c>rotate_half</c>.
/// </para>
/// <para>
/// THE PUBLISHER'S MODEL RUNS IN bfloat16 and <c>model.to(bfloat16)</c> rounds these buffers to bfloat16 too;
/// these tables keep single precision, which is the more exact of the two and is expected to differ from the
/// reference in the last bits.
/// </para>
/// </remarks>
internal static class VoxCpm2Rope
{
    /// <summary>
    /// The cosine and sine caches for a number of positions.
    /// </summary>
    /// <param name="rope">The rotary configuration.</param>
    /// <param name="headDim">The width of a head, which is the rotary width.</param>
    /// <param name="positions">How many positions the caches cover.</param>
    /// <param name="cosine">Receives <c>[positions, headDim / 2]</c> cosines.</param>
    /// <param name="sine">Receives <c>[positions, headDim / 2]</c> sines.</param>
    internal static void Caches(VoxCpm2RopeConfig rope, int headDim, int positions, out float[] cosine,
        out float[] sine)
    {
        if (rope == null)
        {
            throw new ArgumentNullException(nameof(rope));
        }

        int half = headDim / 2;
        if (rope.Factors.Count != half)
        {
            throw new ArgumentException("The rotary configuration has " + rope.Factors.Count + " factors for a head " +
                headDim + " wide.", nameof(headDim));
        }

        var inverse = new float[half];
        var reciprocal = new float[half];
        for (int i = 0; i < half; i++)
        {
            float exponent = (float)(2 * i) / headDim;
            float power = (float)Math.Pow(rope.Theta, exponent);
            inverse[i] = 1f / power;
            reciprocal[i] = 1f / (float)rope.Factors[i];
        }

        float scaling = (float)rope.ScalingFactor;
        cosine = new float[(long)positions * half];
        sine = new float[(long)positions * half];
        for (int p = 0; p < positions; p++)
        {
            for (int i = 0; i < half; i++)
            {
                float frequency = ((float)p * reciprocal[i]) * inverse[i];
                cosine[((long)p * half) + i] = (float)Math.Cos(frequency) * scaling;
                sine[((long)p * half) + i] = (float)Math.Sin(frequency) * scaling;
            }
        }
    }

    /// <summary>
    /// The frequencies of <c>SinusoidalPosEmb</c> for an embedding <paramref name="dim"/> wide:
    /// <c>exp(j * -(ln(10000) / (dim / 2 - 1)))</c> for <c>j</c> = 0 .. dim / 2 - 1, in single precision.
    /// </summary>
    /// <param name="dim">The embedding width.</param>
    /// <returns>The <c>dim / 2</c> frequencies.</returns>
    internal static float[] TimeFrequencies(int dim)
    {
        if (dim < 4 || dim % 2 != 0)
        {
            throw new ArgumentException("A sinusoidal embedding is an even width of at least four.", nameof(dim));
        }

        int half = dim / 2;
        float step = (float)-(Math.Log(10000) / (half - 1));
        var frequencies = new float[half];
        for (int j = 0; j < half; j++)
        {
            frequencies[j] = (float)Math.Exp((float)j * step);
        }

        return frequencies;
    }

    /// <summary>The scale the time embedding multiplies its time step by before the frequencies.</summary>
    internal const float TimeScale = 1000f;

    /// <summary>
    /// The sinusoidal embedding of one time step, <c>[sin(a_0..), cos(a_0..)]</c> with <c>a_j = (1000 * t) * f_j</c>,
    /// in double precision - what the export folds the constant <c>delta_time_mlp(sinus(0))</c> from.
    /// </summary>
    /// <param name="t">The time step.</param>
    /// <param name="dim">The embedding width.</param>
    /// <returns>The embedding.</returns>
    internal static double[] TimeEmbedding(double t, int dim)
    {
        float[] frequencies = TimeFrequencies(dim);
        var embedding = new double[dim];
        for (int j = 0; j < frequencies.Length; j++)
        {
            double angle = (TimeScale * t) * frequencies[j];
            embedding[j] = Math.Sin(angle);
            embedding[frequencies.Length + j] = Math.Cos(angle);
        }

        return embedding;
    }
}
