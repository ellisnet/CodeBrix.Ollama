using System;
using System.Collections.Generic;
using System.Threading;
using System.Threading.Tasks;

namespace CodeBrix.Ollama.ModelRunner; //was previously: OpenBMB/VoxCPM src/voxcpm/model/voxcpm2.py@300e426 (VoxCPM2Model._inference, L1032-1125);

/// <summary>
/// VoxCPM2's networks as the exported graphs compute them: the prompt through the token embedding and both
/// language models, the heads, the diffusion transformer on a guidance batch of two, and a generated patch fed
/// back through the local encoder and both language models.
/// </summary>
/// <remarks>
/// <para>
/// THE PROMPT (<c>voxcpm2.py</c> L1032-1081, voice design, where every position is text). The embeddings go
/// through the text-semantic LM with an empty cache; the text positions skip the FSQ, so its unquantized
/// <c>hidden_states</c> are what the residual LM gets, beside noughts where the audio embeddings would be. The
/// last row of each LM's output drives the first patch.
/// </para>
/// <para>
/// A STEP (L1098-1125). The patch, transposed from the estimator's channel-major <c>[64, 4]</c> to the local
/// encoder's frame-major <c>[4, 64]</c>, becomes one embedding; that goes through the text-semantic LM, whose FSQ
/// output drives the next patch, and the FSQ output and the embedding together go through the residual LM. The
/// caches are passed from one call to the next as the very tensors the graphs returned, never copied.
/// </para>
/// <para>
/// ONE SYNTHESIS AT A TIME. The estimator's input buffers are kept and refilled between calls, which is safe
/// because the driver never runs two syntheses on one instance at once.
/// </para>
/// </remarks>
internal sealed class VoxCpm2GraphNetwork : IVoxCpm2Network
{
    private readonly VoxCpm2Bundle bundle;
    private readonly VoxCpm2Graphs graphs;
    private readonly OnnxTensor emptyCache;
    private readonly float[] ditX;
    private readonly float[] ditMu;
    private readonly float[] ditT;
    private readonly float[] ditCond;
    private readonly Dictionary<string, OnnxTensor> ditInputs;

    /// <summary>Wraps a model's graphs.</summary>
    /// <param name="bundle">What the bundle says about them.</param>
    /// <param name="graphs">The graphs.</param>
    internal VoxCpm2GraphNetwork(VoxCpm2Bundle bundle, VoxCpm2Graphs graphs)
    {
        this.bundle = bundle ?? throw new ArgumentNullException(nameof(bundle));
        this.graphs = graphs ?? throw new ArgumentNullException(nameof(graphs));

        PatchValues = bundle.FeatureSize * bundle.PatchSize;
        emptyCache = OnnxTensor.FromFloats(Array.Empty<float>(), 1, bundle.KvHeads, 0, bundle.HeadDim);

        ditX = new float[2 * PatchValues];
        ditMu = new float[2 * bundle.DitConditionSize];
        ditT = new float[2];
        ditCond = new float[2 * PatchValues];
        ditInputs = new Dictionary<string, OnnxTensor>(StringComparer.Ordinal)
        {
            ["x"] = OnnxTensor.FromFloats(ditX, 2, bundle.FeatureSize, bundle.PatchSize),
            ["mu"] = OnnxTensor.FromFloats(ditMu, 2, bundle.DitConditionSize),
            ["t"] = OnnxTensor.FromFloats(ditT, 2),
            ["cond"] = OnnxTensor.FromFloats(ditCond, 2, bundle.FeatureSize, bundle.PatchSize),
        };
    }

    /// <inheritdoc />
    public int PatchValues { get; }

    /// <inheritdoc />
    public async Task<VoxCpm2LmState> PrefillAsync(long[] ids, CancellationToken cancellationToken)
    {
        int n = ids.Length;
        int h = bundle.HiddenSize;
        if (n < 1) throw new ArgumentException("The prompt is empty.", nameof(ids));
        if (n > bundle.MaxPositions)
        {
            throw new InferenceException($"The prompt is {n} tokens, and the VoxCPM2 cache holds {bundle.MaxPositions}.");
        }

        IReadOnlyDictionary<string, OnnxTensor> embedded = await graphs.TextEmbedding.RunAsync(
            new Dictionary<string, OnnxTensor>(StringComparer.Ordinal) { ["input_ids"] = OnnxTensor.FromInt64(ids, 1, n) },
            cancellationToken).ConfigureAwait(false);
        OnnxTensor embeds = Require(embedded, "inputs_embeds", (long)n * h, VoxCpm2Bundle.TextEmbeddingRole);

        Dictionary<string, OnnxTensor> baseInputs = new Dictionary<string, OnnxTensor>(StringComparer.Ordinal)
        {
            ["inputs_embeds"] = embeds,
        };
        AddEmptyCache(baseInputs, bundle.BaseLayers);
        IReadOnlyDictionary<string, OnnxTensor> baseOutputs =
            await graphs.BaseLm.RunAsync(baseInputs, cancellationToken).ConfigureAwait(false);
        OnnxTensor hidden = Require(baseOutputs, "hidden_states", (long)n * h, VoxCpm2Bundle.BaseLmRole);

        Dictionary<string, OnnxTensor> residualInputs = new Dictionary<string, OnnxTensor>(StringComparer.Ordinal)
        {
            ["lm_hidden_states"] = hidden,
            ["audio_embeds"] = OnnxTensor.FromFloats(new float[(long)n * h], 1, n, h),
        };
        AddEmptyCache(residualInputs, bundle.ResidualLayers);
        IReadOnlyDictionary<string, OnnxTensor> residualOutputs =
            await graphs.ResidualLm.RunAsync(residualInputs, cancellationToken).ConfigureAwait(false);
        OnnxTensor residual = Require(residualOutputs, "hidden_states", (long)n * h, VoxCpm2Bundle.ResidualLmRole);

        Cache cache = new Cache(
            Presents(baseOutputs, bundle.BaseLayers, n, VoxCpm2Bundle.BaseLmRole),
            Presents(residualOutputs, bundle.ResidualLayers, n, VoxCpm2Bundle.ResidualLmRole));

        return new VoxCpm2LmState(LastRow(hidden.Floats, n, h), LastRow(residual.Floats, n, h), n, cache);
    }

    /// <inheritdoc />
    public async Task<(float[] Mu, float[] StopLogits)> HeadsAsync(VoxCpm2LmState state, CancellationToken cancellationToken)
    {
        int h = bundle.HiddenSize;
        IReadOnlyDictionary<string, OnnxTensor> outputs = await graphs.Heads.RunAsync(
            new Dictionary<string, OnnxTensor>(StringComparer.Ordinal)
            {
                ["lm_hidden"] = OnnxTensor.FromFloats(state.LmHidden, 1, h),
                ["residual_hidden"] = OnnxTensor.FromFloats(state.ResidualHidden, 1, h),
            },
            cancellationToken).ConfigureAwait(false);

        float[] mu = Require(outputs, "dit_mu", bundle.DitConditionSize, VoxCpm2Bundle.HeadsRole).Floats;
        float[] stop = Require(outputs, "stop_logits", 2, VoxCpm2Bundle.HeadsRole).Floats;
        return (mu, stop);
    }

    /// <inheritdoc />
    public async Task<float[]> EstimateAsync(
        float[] x, float[] mu, float t, float[] previous, CancellationToken cancellationToken)
    {
        int size = PatchValues;
        Array.Copy(x, 0, ditX, 0, size);
        Array.Copy(x, 0, ditX, size, size);
        Array.Copy(mu, 0, ditMu, 0, bundle.DitConditionSize); // the unconditional row's mu stays nought
        ditT[0] = t;
        ditT[1] = t;
        Array.Copy(previous, 0, ditCond, 0, size);
        Array.Copy(previous, 0, ditCond, size, size);

        IReadOnlyDictionary<string, OnnxTensor> outputs =
            await graphs.LocalDit.RunAsync(ditInputs, cancellationToken).ConfigureAwait(false);
        return Require(outputs, "velocity", 2L * size, VoxCpm2Bundle.LocalDitRole).Floats;
    }

    /// <inheritdoc />
    public async Task<VoxCpm2LmState> AdvanceAsync(VoxCpm2LmState state, float[] patch, CancellationToken cancellationToken)
    {
        int h = bundle.HiddenSize;
        int d = bundle.FeatureSize;
        int p = bundle.PatchSize;
        int positions = state.Positions + 1;
        if (positions > bundle.MaxPositions)
        {
            throw new InferenceException($"A VoxCPM2 step would need position {positions - 1}, and the cache holds {bundle.MaxPositions}.");
        }

        Cache cache = (Cache)state.Cache;

        // The estimator's [channel][frame] to the local encoder's [frame][channel].
        float[] frames = new float[PatchValues];
        for (int c = 0; c < d; c++)
        {
            for (int f = 0; f < p; f++) frames[f * d + c] = patch[c * p + f];
        }

        IReadOnlyDictionary<string, OnnxTensor> encoded = await graphs.LocalEncoder.RunAsync(
            new Dictionary<string, OnnxTensor>(StringComparer.Ordinal) { ["audio_features"] = OnnxTensor.FromFloats(frames, 1, p, d) },
            cancellationToken).ConfigureAwait(false);
        float[] embedding = Require(encoded, "audio_embeds", h, VoxCpm2Bundle.LocalEncoderRole).Floats;
        OnnxTensor step = OnnxTensor.FromFloats(embedding, 1, 1, h);

        Dictionary<string, OnnxTensor> baseInputs = new Dictionary<string, OnnxTensor>(StringComparer.Ordinal)
        {
            ["inputs_embeds"] = step,
        };
        AddCache(baseInputs, cache.Base, bundle.BaseLayers);
        IReadOnlyDictionary<string, OnnxTensor> baseOutputs =
            await graphs.BaseLm.RunAsync(baseInputs, cancellationToken).ConfigureAwait(false);
        OnnxTensor quantized = Require(baseOutputs, "fsq_hidden_states", h, VoxCpm2Bundle.BaseLmRole);

        Dictionary<string, OnnxTensor> residualInputs = new Dictionary<string, OnnxTensor>(StringComparer.Ordinal)
        {
            ["lm_hidden_states"] = quantized,
            ["audio_embeds"] = step,
        };
        AddCache(residualInputs, cache.Residual, bundle.ResidualLayers);
        IReadOnlyDictionary<string, OnnxTensor> residualOutputs =
            await graphs.ResidualLm.RunAsync(residualInputs, cancellationToken).ConfigureAwait(false);
        OnnxTensor residual = Require(residualOutputs, "hidden_states", h, VoxCpm2Bundle.ResidualLmRole);

        Cache next = new Cache(
            Presents(baseOutputs, bundle.BaseLayers, positions, VoxCpm2Bundle.BaseLmRole),
            Presents(residualOutputs, bundle.ResidualLayers, positions, VoxCpm2Bundle.ResidualLmRole));
        return new VoxCpm2LmState(quantized.Floats, residual.Floats, positions, next);
    }

    private void AddEmptyCache(Dictionary<string, OnnxTensor> inputs, int layers)
    {
        for (int layer = 0; layer < layers; layer++)
        {
            inputs[VoxCpm2Bundle.LayerName(bundle.PastKeyPattern, layer)] = emptyCache;
            inputs[VoxCpm2Bundle.LayerName(bundle.PastValuePattern, layer)] = emptyCache;
        }
    }

    private void AddCache(Dictionary<string, OnnxTensor> inputs, OnnxTensor[] cache, int layers)
    {
        for (int layer = 0; layer < layers; layer++)
        {
            inputs[VoxCpm2Bundle.LayerName(bundle.PastKeyPattern, layer)] = cache[2 * layer];
            inputs[VoxCpm2Bundle.LayerName(bundle.PastValuePattern, layer)] = cache[2 * layer + 1];
        }
    }

    private OnnxTensor[] Presents(IReadOnlyDictionary<string, OnnxTensor> outputs, int layers, int positions, string role)
    {
        long count = (long)bundle.KvHeads * positions * bundle.HeadDim;
        OnnxTensor[] presents = new OnnxTensor[2 * layers];
        for (int layer = 0; layer < layers; layer++)
        {
            presents[2 * layer] = Require(outputs, VoxCpm2Bundle.LayerName(bundle.PresentKeyPattern, layer), count, role);
            presents[2 * layer + 1] = Require(outputs, VoxCpm2Bundle.LayerName(bundle.PresentValuePattern, layer), count, role);
        }

        return presents;
    }

    private static float[] LastRow(float[] values, int rows, int width)
    {
        float[] row = new float[width];
        Array.Copy(values, (long)(rows - 1) * width, row, 0, width);
        return row;
    }

    /// <summary>A graph output, checked to be there, to be float and to hold the expected number of values.</summary>
    internal static OnnxTensor Require(IReadOnlyDictionary<string, OnnxTensor> outputs, string name, long count, string role)
    {
        if (outputs == null || !outputs.TryGetValue(name, out OnnxTensor tensor) || tensor?.Floats == null)
        {
            throw new InferenceException($"The VoxCPM2 {role} graph produced no float output '{name}'.");
        }

        if (tensor.Count != count)
        {
            throw new InferenceException(
                $"The VoxCPM2 {role} graph's output '{name}' holds {tensor.Count} values, and {count} were expected.");
        }

        return tensor;
    }

    /// <summary>Both language models' caches: per layer, the key then the value.</summary>
    private sealed record Cache(OnnxTensor[] Base, OnnxTensor[] Residual);
}
