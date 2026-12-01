using System.Threading;
using System.Threading.Tasks;

namespace CodeBrix.Ollama.ModelRunner;

/// <summary>
/// The four things VoxCPM2's generation loop asks of its networks, so that the loop - the stop rule, the length
/// limits, the retries and the noise - can be exercised without the graphs. <see cref="VoxCpm2GraphNetwork"/> is
/// the real one.
/// </summary>
internal interface IVoxCpm2Network
{
    /// <summary>The values in one patch: latent channels times frames per patch.</summary>
    int PatchValues { get; }

    /// <summary>Runs the prompt through both language models.</summary>
    /// <param name="ids">The prompt's ids.</param>
    /// <param name="cancellationToken">A token to cancel the run.</param>
    /// <returns>The state the first patch is generated from.</returns>
    Task<VoxCpm2LmState> PrefillAsync(long[] ids, CancellationToken cancellationToken);

    /// <summary>The heads for a state: the diffusion transformer's conditioning and the stop logits.</summary>
    /// <param name="state">The state.</param>
    /// <param name="cancellationToken">A token to cancel the run.</param>
    /// <returns>The conditioning <c>mu</c> and the two stop logits.</returns>
    Task<(float[] Mu, float[] StopLogits)> HeadsAsync(VoxCpm2LmState state, CancellationToken cancellationToken);

    /// <summary>
    /// The estimator's velocities for one patch on a classifier-free guidance batch of two: the conditional row,
    /// with <paramref name="mu"/>, then the unconditional row, with <c>mu</c> zeroed.
    /// </summary>
    /// <param name="x">The noisy patch, channel-major.</param>
    /// <param name="mu">The conditioning.</param>
    /// <param name="t">The flow time.</param>
    /// <param name="previous">The previous patch, channel-major; noughts before the first.</param>
    /// <param name="cancellationToken">A token to cancel the run.</param>
    /// <returns><c>2 * PatchValues</c> velocities, conditional first.</returns>
    Task<float[]> EstimateAsync(float[] x, float[] mu, float t, float[] previous, CancellationToken cancellationToken);

    /// <summary>Feeds a generated patch back through the local encoder and both language models.</summary>
    /// <param name="state">The state the patch was generated from.</param>
    /// <param name="patch">The patch, channel-major.</param>
    /// <param name="cancellationToken">A token to cancel the run.</param>
    /// <returns>The state the next patch is generated from.</returns>
    Task<VoxCpm2LmState> AdvanceAsync(VoxCpm2LmState state, float[] patch, CancellationToken cancellationToken);
}
