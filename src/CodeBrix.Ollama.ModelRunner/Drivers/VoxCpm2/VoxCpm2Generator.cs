using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Threading;
using System.Threading.Tasks;

namespace CodeBrix.Ollama.ModelRunner; //was previously: OpenBMB/VoxCPM src/voxcpm/model/voxcpm2.py@300e426 (_generate_with_prompt_cache L937-978, _inference L1083-1125);

/// <summary>
/// VoxCPM2's generation loop for voice design: the prompt once, then patch after patch until the stop head ends
/// the audio or a limit is reached, and the whole of it again with the next seed when the publisher's bad-case
/// rule says the attempt ran away.
/// </summary>
/// <remarks>
/// <para>
/// ONE PATCH (<c>voxcpm2.py</c> L1083-1125). The heads give the diffusion transformer's conditioning and the stop
/// logits from the current hidden states; the flow sampler (<see cref="VoxCpm2FlowSampler"/>) turns 256 fresh
/// standard normal draws, <c>[channel][frame]</c> in order and scaled by the temperature, into the patch,
/// conditioned on the previous patch (noughts before the first); the patch is KEPT; then, when the stop logits'
/// argmax is 1 (a tie is not a stop, as <c>torch.argmax</c> takes the first) and the patch count has reached the
/// minimum, the audio ends. Otherwise the patch is fed back through the local encoder and both language models. A
/// step whose patch ends the audio, or is the last one allowed, skips that feeding back: the reference computes it
/// and never uses it.
/// </para>
/// <para>
/// RETRY (L937-978). With retries on, an attempt that generated at least <c>L * 6.0</c> patches - it never
/// stopped, or stopped late - is thrown away and the whole loop runs again from the same prompt with the seed
/// plus one, up to three attempts in all; when the last is bad as well, it is kept. The prompt's pass through the
/// language models is the same every time, so it is computed once and every attempt starts from it.
/// </para>
/// <para>
/// THE NOISE. The reference reseeds PyTorch's generator once per attempt and draws one <c>randn(1, 64, 4)</c> per
/// patch, which no managed generator reproduces bit for bit. Here each attempt draws from a
/// <see cref="SpeechNoise"/> stream seeded with <c>seed + attempt</c> (as a 64-bit number, so seed 4294967294 plus
/// one does not wrap), 256 numbers per patch: the same seed gives the same speech, and the distribution is the
/// reference's.
/// </para>
/// </remarks>
internal sealed class VoxCpm2Generator
{
    private readonly IVoxCpm2Network network;
    private readonly VoxCpm2FlowSampler sampler;
    private readonly float temperature;
    private readonly bool retry;
    private readonly int maxAttempts;

    /// <summary>Creates the loop.</summary>
    /// <param name="network">The networks.</param>
    /// <param name="sampler">The flow sampler.</param>
    /// <param name="temperature">The noise scale.</param>
    /// <param name="retry">Whether a bad case is retried.</param>
    /// <param name="maxAttempts">The most attempts, at least one.</param>
    internal VoxCpm2Generator(
        IVoxCpm2Network network, VoxCpm2FlowSampler sampler, float temperature, bool retry, int maxAttempts)
    {
        this.network = network ?? throw new ArgumentNullException(nameof(network));
        this.sampler = sampler ?? throw new ArgumentNullException(nameof(sampler));
        this.temperature = temperature;
        this.retry = retry;
        this.maxAttempts = Math.Max(1, maxAttempts);
    }

    /// <summary>Generates the patches for a prompt.</summary>
    /// <param name="ids">The prompt's ids.</param>
    /// <param name="limits">The limits for this prompt.</param>
    /// <param name="seed">The synthesis's seed; attempt <c>k</c> draws from <c>seed + k</c>.</param>
    /// <param name="cancellationToken">A token to cancel the generation.</param>
    /// <returns>The kept attempt and what it cost.</returns>
    internal async Task<VoxCpm2Generation> GenerateAsync(
        long[] ids, VoxCpm2Limits limits, uint seed, CancellationToken cancellationToken)
    {
        Stopwatch clock = Stopwatch.StartNew();
        VoxCpm2LmState prompt = await network.PrefillAsync(ids, cancellationToken).ConfigureAwait(false);
        TimeSpan prefill = clock.Elapsed;

        clock.Restart();
        int generated = 0;
        int attempt = 0;
        while (true)
        {
            SpeechNoise noise = new SpeechNoise((ulong)seed + (ulong)attempt);
            (List<float[]> patches, bool stopped) =
                await RunAttemptAsync(prompt, limits, noise, cancellationToken).ConfigureAwait(false);
            generated += patches.Count;

            bool bad = retry && patches.Count >= limits.BadCasePatches;
            if (bad && attempt + 1 < maxAttempts)
            {
                attempt++;
                continue;
            }

            return new VoxCpm2Generation(
                patches, stopped ? FinishReason.Stop : limits.AtLimit, attempt + 1, generated, prefill, clock.Elapsed);
        }
    }

    private async Task<(List<float[]> Patches, bool Stopped)> RunAttemptAsync(
        VoxCpm2LmState prompt, VoxCpm2Limits limits, SpeechNoise noise, CancellationToken cancellationToken)
    {
        int size = network.PatchValues;
        List<float[]> patches = new List<float[]>();
        VoxCpm2LmState state = prompt;
        float[] previous = new float[size];

        for (int i = 0; i < limits.MaxPatches; i++)
        {
            cancellationToken.ThrowIfCancellationRequested();

            (float[] mu, float[] stopLogits) = await network.HeadsAsync(state, cancellationToken).ConfigureAwait(false);
            bool stop = stopLogits[1] > stopLogits[0];

            float[] patch = new float[size];
            noise.Fill(patch);
            if (temperature != 1f)
            {
                for (int j = 0; j < size; j++) patch[j] *= temperature;
            }

            float[] condition = previous;
            await sampler.SolveAsync(
                patch,
                (x, t, token) => network.EstimateAsync(x, mu, t, condition, token),
                cancellationToken).ConfigureAwait(false);
            patches.Add(patch);

            if (stop && i + 1 >= limits.MinPatches) return (patches, true);
            if (i + 1 == limits.MaxPatches) break;

            state = await network.AdvanceAsync(state, patch, cancellationToken).ConfigureAwait(false);
            previous = patch;
        }

        return (patches, false);
    }
}
