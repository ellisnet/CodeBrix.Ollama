using System;
using System.Buffers.Binary;
using System.Globalization;

namespace CodeBrix.Ollama.ModelManager; //was previously: conversion/llama.py@b10221, conversion/base.py@b10221;

/// <summary>
/// The Llama 3 scaling of the rotary embedding: the parameters a <c>config.json</c> declares for it, and the
/// per-frequency factors the inference engine reads out of a <c>rope_freqs.weight</c> tensor.
/// </summary>
/// <remarks>
/// <para>
/// Llama 3 scaling is the one kind of scaled rotary embedding that writes NO key-value at all. The engine's own
/// converter recognises the rope type and deliberately leaves the scaling keys out, and instead SYNTHESIZES a
/// tensor that is not in the checkpoint: one 32-bit factor per rotary frequency, half a head wide, which the
/// engine divides each frequency by. It is written before every tensor the checkpoint holds, because the
/// engine's converter emits its generated tensors first, and it counts towards the parameter total that names
/// the model's size.
/// </para>
/// <para>
/// THE ARITHMETIC IS SINGLE PRECISION, step for step, because that is what the engine's converter computes in:
/// the frequencies are a 32-bit tensor, every operation on them rounds to 32 bits, and two of its divisions are
/// written as a reciprocal followed by a multiplication - so they are here too, since that rounds differently
/// from a single division. The configuration's own numbers - the factor, the two frequency factors, the original
/// context length - are double precision until they meet a 32-bit value. The one step that cannot be reproduced
/// to the bit everywhere is the power: the engine's tensor library computes it with a vectorized routine whose
/// error bound is one unit in the last place, and this computes it in double precision and rounds once, which is
/// the correctly rounded value. The two agree except where the true power lies within a hair of halfway between
/// two 32-bit numbers.
/// </para>
/// </remarks>
internal sealed class Llama3RopeScaling
{
    /// <summary>The rope type, as a configuration spells it, that this scaling answers to.</summary>
    internal const string RopeType = "llama3";

    /// <summary>The name of the tensor the factors are written as.</summary>
    internal const string TensorName = "rope_freqs.weight";

    /// <summary>The scaling factor the engine's converter assumes when the configuration names none.</summary>
    internal const double DefaultFactor = 8.0;

    /// <summary>The low frequency factor the engine's converter assumes when the configuration names none.</summary>
    internal const double DefaultLowFrequencyFactor = 1.0;

    /// <summary>The high frequency factor the engine's converter assumes when the configuration names none.</summary>
    internal const double DefaultHighFrequencyFactor = 4.0;

    /// <summary>
    /// The original context length the engine's converter assumes when the configuration names none.
    /// </summary>
    internal const double DefaultOriginalContextLength = 8192.0;

    /// <summary>The rotary base the engine's converter assumes when the configuration names none.</summary>
    internal const double DefaultRopeTheta = 10000.0;

    internal Llama3RopeScaling(double factor, double lowFrequencyFactor, double highFrequencyFactor,
        double originalContextLength, double ropeTheta, long dimension)
    {
        if (dimension <= 0)
        {
            throw new CheckpointFormatException("The checkpoint's config.json gives an attention head a width of " +
                dimension.ToString(CultureInfo.InvariantCulture) + ", so its rotary frequencies cannot be scaled.");
        }

        Factor = factor;
        LowFrequencyFactor = lowFrequencyFactor;
        HighFrequencyFactor = highFrequencyFactor;
        OriginalContextLength = originalContextLength;
        RopeTheta = ropeTheta;
        Dimension = dimension;
    }

    /// <summary>How much the lowest frequencies are slowed down: <c>factor</c>.</summary>
    internal double Factor { get; }

    /// <summary>Where the smoothed band ends at the low frequencies: <c>low_freq_factor</c>.</summary>
    internal double LowFrequencyFactor { get; }

    /// <summary>Where the smoothed band ends at the high frequencies: <c>high_freq_factor</c>.</summary>
    internal double HighFrequencyFactor { get; }

    /// <summary>The context length the model was first trained at: <c>original_max_position_embeddings</c>.</summary>
    internal double OriginalContextLength { get; }

    /// <summary>The rotary base, <c>rope_theta</c>.</summary>
    internal double RopeTheta { get; }

    /// <summary>The width of one attention head, which the rotary frequencies span.</summary>
    internal long Dimension { get; }

    /// <summary>How many factors there are: one for every pair of a head's dimensions.</summary>
    internal int FactorCount
    {
        get { return (int)((Dimension + 1) / 2); }
    }

    /// <summary>
    /// Computes the factor for every rotary frequency, in the engine converter's own single-precision steps.
    /// </summary>
    /// <returns>One factor per frequency: 1 for a high frequency, <see cref="Factor"/> for a low one, and a
    /// smooth blend of the two in between.</returns>
    internal float[] ComputeFactors()
    {
        var factors = new float[FactorCount];
        float theta = (float)RopeTheta;
        float dimension = Dimension;
        float twoPi = (float)(2.0 * Math.PI);
        float originalContextLength = (float)OriginalContextLength;
        float lowFrequencyFactor = (float)LowFrequencyFactor;

        //The two wavelength bounds are worked out in double precision, as plain numbers, and only rounded to
        //32 bits when they are compared with a 32-bit wavelength.
        float lowFrequencyWavelength = (float)(OriginalContextLength / LowFrequencyFactor);
        float highFrequencyWavelength = (float)(OriginalContextLength / HighFrequencyFactor);
        float band = (float)(HighFrequencyFactor - LowFrequencyFactor);
        float factor = (float)Factor;

        for (int i = 0; i < factors.Length; i++)
        {
            float exponent = (2 * i) / dimension;
            float power = (float)Math.Pow(theta, exponent);
            float frequency = 1f / power;

            //2 * pi / frequency is a reciprocal followed by a multiplication in the engine's tensor library.
            float reciprocal = 1f / frequency;
            float wavelength = reciprocal * twoPi;
            if (wavelength < highFrequencyWavelength)
            {
                factors[i] = 1f;
            }
            else if (wavelength > lowFrequencyWavelength)
            {
                factors[i] = factor;
            }
            else
            {
                //So is original_context_length / wavelength.
                float inverseWavelength = 1f / wavelength;
                float ratio = inverseWavelength * originalContextLength;
                float shifted = ratio - lowFrequencyFactor;
                float smooth = shifted / band;
                float remainder = 1f - smooth;
                float scaled = remainder / factor;
                float blended = scaled + smooth;
                factors[i] = 1f / blended;
            }
        }

        return factors;
    }

    /// <summary>The factors as the little-endian 32-bit floats a GGUF file stores.</summary>
    /// <returns>The bytes, four per factor.</returns>
    internal byte[] ComputeFactorBytes()
    {
        float[] factors = ComputeFactors();
        var bytes = new byte[factors.Length * sizeof(float)];
        for (int i = 0; i < factors.Length; i++)
        {
            BinaryPrimitives.WriteSingleLittleEndian(bytes.AsSpan(i * sizeof(float)), factors[i]);
        }

        return bytes;
    }

    /// <summary>
    /// Reads the Llama 3 scaling out of a configuration's rotary parameters, filling in what they leave out the
    /// way the engine's converter does.
    /// </summary>
    /// <param name="parameters">The rotary parameters the configuration declares.</param>
    /// <param name="ropeTheta">The rotary base, already resolved.</param>
    /// <param name="originalContextLength">
    /// The model-level <c>original_max_position_embeddings</c>, used when the parameters do not carry one, or
    /// <see langword="null"/>.
    /// </param>
    /// <param name="dimension">The width of one attention head.</param>
    /// <returns>The scaling.</returns>
    /// <exception cref="CheckpointFormatException">A parameter is present but is not a number.</exception>
    internal static Llama3RopeScaling Read(HuggingFaceConfig parameters, double ropeTheta,
        double? originalContextLength, long dimension)
    {
        double factor = ReadNumber(parameters, "factor", DefaultFactor);
        double low = ReadNumber(parameters, "low_freq_factor", DefaultLowFrequencyFactor);
        double high = ReadNumber(parameters, "high_freq_factor", DefaultHighFrequencyFactor);
        double context = ReadNumber(parameters, "original_max_position_embeddings",
            originalContextLength ?? DefaultOriginalContextLength);
        return new Llama3RopeScaling(factor, low, high, context, ropeTheta, dimension);
    }

    private static double ReadNumber(HuggingFaceConfig parameters, string key, double fallback)
    {
        if (!parameters.Contains(key))
        {
            return fallback;
        }

        if (!parameters.TryGetDouble(new[] { key }, out double value))
        {
            throw new CheckpointFormatException("The checkpoint's config.json gives the llama3 rope scaling a " +
                key + " that is not a number.");
        }

        return value;
    }
}
