using System;
using System.Collections.Generic;

namespace CodeBrix.Ollama.ModelManager; //was previously: snac/layers.py@8f79a718;

/// <summary>
/// One <c>Snake1d</c> activation of a SNAC model: <c>x + sin(alpha * x)^2 / (alpha + 1e-9)</c>, with one
/// learned <c>alpha</c> per channel held as a <c>[1, channels, 1]</c> parameter.
/// </summary>
internal sealed class SnacSnakeLayout
{
    /// <summary>
    /// What the publisher's activation adds to <c>alpha</c> before taking its reciprocal, so that a channel
    /// whose <c>alpha</c> trained to nought does not divide by it.
    /// </summary>
    internal const float AlphaEpsilon = 1e-9f;

    internal SnacSnakeLayout(string module, int channels)
    {
        if (string.IsNullOrEmpty(module))
        {
            throw new ArgumentException("A module path is required.", nameof(module));
        }

        if (channels < 1)
        {
            throw new ArgumentException("The activation " + module + " has no channels.", nameof(channels));
        }

        Module = module;
        Channels = channels;
    }

    /// <summary>The module path, for example <c>decoder.model.2.block.0</c>.</summary>
    internal string Module { get; }

    /// <summary>The number of channels, which is the number of <c>alpha</c> values.</summary>
    internal int Channels { get; }

    /// <summary>The name of the <c>alpha</c> parameter.</summary>
    internal string AlphaName => Module + ".alpha";

    /// <summary>The name the graph gives the reciprocal worked out from <c>alpha</c> at export time.</summary>
    internal string ReciprocalName => Module + ".alpha_reciprocal";

    /// <summary>The shape of <c>alpha</c>: <c>[1, channels, 1]</c>, which broadcasts over a batch and a time axis.</summary>
    internal IReadOnlyList<long> AlphaShape => new long[] { 1, Channels, 1 };

    /// <summary>
    /// The reciprocal the activation multiplies by, worked out the way the publisher's code works it out:
    /// <c>(alpha + 1e-9).reciprocal()</c> in single precision, one rounding for the sum and one for the
    /// reciprocal.
    /// </summary>
    /// <param name="alpha">The learned values.</param>
    /// <returns>The reciprocals, in the same order.</returns>
    internal static float[] Reciprocal(IReadOnlyList<float> alpha)
    {
        if (alpha == null)
        {
            throw new ArgumentNullException(nameof(alpha));
        }

        var result = new float[alpha.Count];
        for (int i = 0; i < result.Length; i++)
        {
            float sum = alpha[i] + AlphaEpsilon;
            result[i] = 1f / sum;
        }

        return result;
    }

    /// <summary>Returns the module path.</summary>
    /// <returns>The value of <see cref="Module"/>.</returns>
    public override string ToString()
    {
        return Module;
    }
}
