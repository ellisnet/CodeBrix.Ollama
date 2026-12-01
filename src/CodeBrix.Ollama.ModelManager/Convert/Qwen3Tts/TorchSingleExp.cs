using System;

namespace CodeBrix.Ollama.ModelManager; //was previously: SLEEF sleefsimdsp.c xexpf (the u10 single-precision exponential PyTorch's CPU kernels vectorize with);

/// <summary>
/// The single-precision exponential the engine converter's tensor library computes on the CPU, reproduced to the
/// bit: SLEEF's 1.0-ULP <c>expf</c> with fused multiply-adds, which is what PyTorch's vectorized <c>exp</c> and
/// <c>silu</c> kernels call on both x86-64 and AArch64.
/// </summary>
/// <remarks>
/// <para>
/// It matters because the engine's converter writes <c>exp(alpha)</c> and <c>1 / (exp(beta) + 1e-9)</c> for every
/// snake activation of the Qwen3-TTS audio decoder, as single-precision floats: a correctly rounded exponential -
/// the platform's <see cref="MathF.Exp"/> - differs from PyTorch's in the last bit for about one value in ten.
/// With this one every folded snake parameter of the published checkpoint matched the engine's own conversion bit
/// for bit. The same function is the exponential inside the text projection's <c>silu</c>.
/// </para>
/// <para>
/// The algorithm: <c>q = rint(d / ln 2)</c>; <c>s = d - q ln 2</c> with ln 2 split into a high and a low part;
/// a degree-six polynomial in <c>s</c>; scaled by <c>2^q</c> in two halves; zero below -104 and infinity above 100.
/// </para>
/// </remarks>
internal static class TorchSingleExp
{
    private const float InverseLn2 = 1.442695040888963407359924681001892137426645954152985934135449406931f;
    private const float Ln2High = 0.693145751953125f;
    private const float Ln2Low = 1.428606765330187045e-06f;

    /// <summary>Computes <c>e^d</c> exactly as PyTorch's vectorized single-precision exponential does.</summary>
    /// <param name="d">The exponent.</param>
    /// <returns>The exponential.</returns>
    internal static float Exp(float d)
    {
        if (float.IsNaN(d))
        {
            return float.NaN;
        }

        if (d < -104f)
        {
            return 0f;
        }

        if (d > 100f)
        {
            return float.PositiveInfinity;
        }

        int q = (int)MathF.Round(d * InverseLn2, MidpointRounding.ToEven);
        float qf = q;
        float s = MathF.FusedMultiplyAdd(qf, -Ln2High, d);
        s = MathF.FusedMultiplyAdd(qf, -Ln2Low, s);

        float u = 0.000198527617612853646278381f;
        u = MathF.FusedMultiplyAdd(u, s, 0.00139304355252534151077271f);
        u = MathF.FusedMultiplyAdd(u, s, 0.00833336077630519866943359f);
        u = MathF.FusedMultiplyAdd(u, s, 0.0416664853692054748535156f);
        u = MathF.FusedMultiplyAdd(u, s, 0.166666671633720397949219f);
        u = MathF.FusedMultiplyAdd(u, s, 0.5f);
        u = 1.0f + MathF.FusedMultiplyAdd(s * s, u, s);

        // 2^q applied in two halves, so that neither factor leaves the normal range.
        int half = q >> 1;
        return u * PowerOfTwo(half) * PowerOfTwo(q - half);
    }

    private static float PowerOfTwo(int exponent)
    {
        return BitConverter.Int32BitsToSingle((exponent + 0x7f) << 23);
    }
}
