using System;
using System.Threading;
using System.Threading.Tasks;

namespace CodeBrix.Ollama.ModelRunner; //was previously: OpenBMB/VoxCPM src/voxcpm/modules/locdit/unified_cfm.py@300e426 (UnifiedCFM.forward and solve_euler, L51-136);

/// <summary>
/// VoxCPM2's flow-matching sampler for one patch: an Euler solve from noise at <c>t = 1</c> to data at <c>t = 0</c>
/// over a sway-sampled schedule, with classifier-free guidance in its CFG-Zero* form.
/// </summary>
/// <remarks>
/// <para>
/// THE SCHEDULE. <c>lin = linspace(1, 0, n + 1)</c>, then <c>t_span = lin + s * (cos(pi / 2 * lin) - 1 + lin)</c>
/// with the sway coefficient <c>s</c> (1.0 as published). For <c>n = 10</c> that is 1.0, 0.956434, 0.909017,
/// 0.853990, 0.787785, 0.707107, 0.609017, 0.491007, 0.351057, 0.187688, 0.0. Everything is single precision, as
/// the reference computes it in its model's dtype; the reference's own dtype is bfloat16, so its schedule differs
/// from this one in the third decimal, which is expected.
/// </para>
/// <para>
/// THE STEPS. <c>x = z * temperature</c>, <c>t = t_span[0]</c>, <c>dt = t_span[0] - t_span[1]</c>; then for
/// <c>step = 1 .. n</c>: the velocity is nought for the first <c>max(1, int((n + 1) * 0.04))</c> steps when
/// CFG-Zero* is on (the estimator is not even run), and otherwise the estimator is run ONCE on a batch of two -
/// the conditional row with <c>mu</c>, the unconditional row with <c>mu</c> zeroed and the same <c>x</c>,
/// <c>t</c> and previous patch - and the two velocities are combined as
/// <c>v = vu * s* + cfg * (vc - vu * s*)</c>, where <c>s* = &lt;vc, vu&gt; / (|vu|^2 + 1e-8)</c> over the whole patch
/// (1 without CFG-Zero*); then <c>x = x - dt * v</c>, <c>t = t - dt</c>, and <c>dt = t - t_span[step + 1]</c> for
/// every step but the last. With the published ten steps that is nine estimator calls a patch.
/// </para>
/// </remarks>
internal sealed class VoxCpm2FlowSampler
{
    private readonly float cfgValue;
    private readonly bool cfgZeroStar;
    private readonly double epsilon;

    /// <summary>Creates a sampler.</summary>
    /// <param name="timesteps">The Euler steps, at least one.</param>
    /// <param name="cfgValue">The guidance scale.</param>
    /// <param name="swayCoefficient">The schedule's sway coefficient.</param>
    /// <param name="cfgZeroStar">Whether to use CFG-Zero*: the zeroed first steps and the optimized scale.</param>
    /// <param name="epsilon">The small number added to the unconditional norm.</param>
    /// <param name="zeroInitFraction">The fraction of the schedule's points whose steps are zeroed (at least one).</param>
    internal VoxCpm2FlowSampler(
        int timesteps, float cfgValue, double swayCoefficient, bool cfgZeroStar, double epsilon, double zeroInitFraction)
    {
        if (timesteps < 1) throw new ArgumentOutOfRangeException(nameof(timesteps), timesteps, "At least one step is needed.");

        Timesteps = timesteps;
        this.cfgValue = cfgValue;
        this.cfgZeroStar = cfgZeroStar;
        this.epsilon = epsilon;
        TimeSpan = SwaySchedule(timesteps, swayCoefficient);
        ZeroInitSteps = cfgZeroStar ? ZeroInitStepCount(timesteps, zeroInitFraction) : 0;
    }

    /// <summary>The Euler steps.</summary>
    internal int Timesteps { get; }

    /// <summary>The schedule: <see cref="Timesteps"/> + 1 times from 1 down to 0.</summary>
    internal float[] TimeSpan { get; }

    /// <summary>The first steps whose velocity is nought, under CFG-Zero*; nought without it.</summary>
    internal int ZeroInitSteps { get; }

    /// <summary>How many times one patch runs the estimator.</summary>
    internal int EstimatorCalls => Math.Max(0, Timesteps - ZeroInitSteps);

    /// <summary>
    /// The sway-sampled schedule: <c>lin + coefficient * (cos(pi / 2 * lin) - 1 + lin)</c> over
    /// <c>lin = linspace(1, 0, n + 1)</c>, in single precision.
    /// </summary>
    /// <param name="timesteps">The steps, <c>n</c>.</param>
    /// <param name="coefficient">The sway coefficient.</param>
    /// <returns>The <c>n + 1</c> times.</returns>
    internal static float[] SwaySchedule(int timesteps, double coefficient)
    {
        float[] schedule = new float[timesteps + 1];
        float sway = (float)coefficient;
        float halfPi = (float)(Math.PI / 2);
        double step = -1.0 / timesteps;
        int halfway = (timesteps + 1) / 2;

        for (int k = 0; k <= timesteps; k++)
        {
            // torch.linspace's own arithmetic: from the start for the first half, from the end for the rest.
            float lin = (float)(k < halfway ? 1.0 + step * k : 0.0 - step * (timesteps - k));
            schedule[k] = lin + sway * (MathF.Cos(halfPi * lin) - 1f + lin);
        }

        return schedule;
    }

    /// <summary>CFG-Zero*'s zeroed steps: <c>max(1, int(len(t_span) * fraction))</c>.</summary>
    /// <param name="timesteps">The steps, <c>n</c>; the schedule has <c>n + 1</c> points.</param>
    /// <param name="fraction">The fraction, 0.04 as published.</param>
    /// <returns>The count: 1 for every <c>n</c> up to 48.</returns>
    internal static int ZeroInitStepCount(int timesteps, double fraction) => Math.Max(1, (int)((timesteps + 1) * fraction));

    /// <summary>
    /// Classifier-free guidance: <c>v = vu * s + cfg * (vc - vu * s)</c>, where <c>s</c> is CFG-Zero*'s optimized
    /// scale <c>&lt;vc, vu&gt; / (&lt;vu, vu&gt; + epsilon)</c> over the whole patch, or 1 without CFG-Zero*.
    /// </summary>
    /// <param name="conditional">The conditional velocity, <c>vc</c>.</param>
    /// <param name="unconditional">The unconditional velocity, <c>vu</c>.</param>
    /// <param name="cfg">The guidance scale.</param>
    /// <param name="zeroStar">Whether to use the optimized scale.</param>
    /// <param name="epsilon">The small number added to the norm.</param>
    /// <param name="velocity">Where the guided velocity goes; the same length as the two inputs.</param>
    internal static void Guide(
        ReadOnlySpan<float> conditional,
        ReadOnlySpan<float> unconditional,
        float cfg,
        bool zeroStar,
        double epsilon,
        Span<float> velocity)
    {
        float scale = 1f;
        if (zeroStar)
        {
            double dot = 0;
            double norm = 0;
            for (int i = 0; i < conditional.Length; i++)
            {
                dot += (double)conditional[i] * unconditional[i];
                norm += (double)unconditional[i] * unconditional[i];
            }

            scale = (float)(dot / (norm + epsilon));
        }

        for (int i = 0; i < velocity.Length; i++)
        {
            float scaled = unconditional[i] * scale;
            velocity[i] = scaled + cfg * (conditional[i] - scaled);
        }
    }

    /// <summary>Solves one patch in place, from the noise in <paramref name="x"/> to the patch.</summary>
    /// <param name="x">The scaled noise on entry and the patch on return, channel-major.</param>
    /// <param name="estimate">
    /// The estimator for this patch: given <c>x</c> and <c>t</c>, the velocities of the conditional row followed by
    /// the unconditional row, <c>2 * x.Length</c> values. The array may be the caller's own buffer; it is read
    /// before the next call.
    /// </param>
    /// <param name="cancellationToken">A token to cancel the solve.</param>
    /// <returns>A task that completes when <paramref name="x"/> holds the patch.</returns>
    internal async Task SolveAsync(
        float[] x, Func<float[], float, CancellationToken, Task<float[]>> estimate, CancellationToken cancellationToken)
    {
        int size = x.Length;
        float[] velocity = new float[size];
        float t = TimeSpan[0];
        float dt = TimeSpan[0] - TimeSpan[1];

        for (int step = 1; step <= Timesteps; step++)
        {
            if (step > ZeroInitSteps)
            {
                float[] both = await estimate(x, t, cancellationToken).ConfigureAwait(false);
                if (both == null || both.Length != 2 * size)
                {
                    throw new InferenceException(
                        $"The VoxCPM2 estimator returned {both?.Length ?? 0} velocities for a batch of two patches of {size}.");
                }

                Guide(both.AsSpan(0, size), both.AsSpan(size, size), cfgValue, cfgZeroStar, epsilon, velocity);
                for (int i = 0; i < size; i++) x[i] -= dt * velocity[i];
            }

            // A zeroed step leaves x as it is: x - dt * 0.
            t -= dt;
            if (step < Timesteps) dt = t - TimeSpan[step + 1];
        }
    }
}
