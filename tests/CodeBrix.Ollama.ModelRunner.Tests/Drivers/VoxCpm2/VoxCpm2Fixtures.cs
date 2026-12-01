using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Threading;
using System.Threading.Tasks;

namespace CodeBrix.Ollama.ModelRunner.Tests;

/// <summary>
/// The VoxCPM2 driver's fixtures and stand-ins: the bundle's real <c>voxcpm2.json</c>, a reduced copy of the
/// publisher's tokenizer with the vectors it must reproduce, a stand-in graph, and a scripted network for the
/// generation loop.
/// </summary>
/// <remarks>
/// <para>
/// THE METADATA, <c>Fixtures/VoxCpm2/voxcpm2.json</c>, is the file ModelManager's <c>ExportRoute.VoxCpm2</c> wrote
/// for <c>hf.co/openbmb/VoxCPM2:7936080b41163874f38610f46f438e2c0757f9fd-onnx</c>, byte for byte.
/// </para>
/// <para>
/// THE TOKENIZER, <c>Fixtures/VoxCpm2/tokenizer.json</c> and <c>tokenizer_config.json</c>, is the publisher's
/// (<c>openbmb/VoxCPM2</c> at that revision, Apache-2.0) REDUCED to what the ten texts of <c>vectors.json</c> can
/// reach: every vocabulary entry that is a substring of one of their normalized texts, the 256 byte tokens, ids
/// 0 to 2 and 100 to 112, every multi-character CJK entry a produced token cleans to, and every merge whose two
/// pieces are kept and whose result is such a substring - all with their own ids, and the merges in their own
/// order. A merge that can never see its pair in these texts cannot change how they are tokenized, so the reduced
/// file tokenizes them exactly as the whole one does. <c>tokenizer_config.json</c> keeps only
/// <c>added_tokens_decoder</c>, whole.
/// </para>
/// <para>
/// THE VECTORS ARE PROVISIONAL. They were computed by two independent standard-library Python re-implementations
/// of the recipe - one merging pair by pair, the other with Hugging Face <c>tokenizers</c>' own heap and stale-entry
/// rule - over the whole published <c>tokenizer.json</c>, and the two agree on all ten; neither is Hugging Face
/// <c>tokenizers</c> itself, which is not installed anywhere here. The first is the graph contract's illustrative
/// vector. Confirm them with <c>LlamaTokenizerFast</c> and the publisher's <c>mask_multichar_chinese_tokens</c>
/// before treating them as the reference's.
/// </para>
/// </remarks>
internal static class VoxCpm2Fixtures
{
    /// <summary>The fixtures' folder beside the test assembly.</summary>
    internal static string Folder => Path.Combine(AppContext.BaseDirectory, "Fixtures", "VoxCpm2");

    /// <summary>The real metadata's text.</summary>
    internal static string MetadataJson => File.ReadAllText(Path.Combine(Folder, "voxcpm2.json"));

    /// <summary>The real metadata, parsed.</summary>
    internal static VoxCpm2Bundle Bundle() => VoxCpm2Bundle.Parse(MetadataJson, "voxcpm2.json");

    /// <summary>The real metadata with one change made to it, parsed.</summary>
    /// <param name="change">The change.</param>
    /// <returns>The bundle.</returns>
    internal static VoxCpm2Bundle Bundle(Action<JsonObject> change)
    {
        JsonObject root = JsonNode.Parse(MetadataJson).AsObject();
        change(root);
        return VoxCpm2Bundle.Parse(root.ToJsonString(), "changed voxcpm2.json");
    }

    /// <summary>One graph's entry in the metadata's <c>graphs</c> list.</summary>
    /// <param name="root">The metadata.</param>
    /// <param name="role">The graph's role.</param>
    /// <returns>The entry.</returns>
    internal static JsonObject GraphEntry(JsonObject root, string role) =>
        root["graphs"].AsArray().Select(g => g.AsObject()).Single(g => (string)g["role"] == role);

    /// <summary>The reduced tokenizer.</summary>
    internal static VoxCpm2TextTokenizer Tokenizer() =>
        new VoxCpm2TextTokenizer(
            SentencePieceBpeTokenizer.Parse(
                File.ReadAllText(Path.Combine(Folder, "tokenizer.json")),
                File.ReadAllText(Path.Combine(Folder, "tokenizer_config.json")),
                "fixture"),
            new[] { 101 });

    /// <summary>The ten vectors.</summary>
    internal static IReadOnlyList<Vector> Vectors()
    {
        using JsonDocument document = JsonDocument.Parse(File.ReadAllText(Path.Combine(Folder, "vectors.json")));
        List<Vector> vectors = new List<Vector>();
        foreach (JsonElement entry in document.RootElement.EnumerateArray())
        {
            vectors.Add(new Vector(
                entry.GetProperty("description").ValueKind == JsonValueKind.Null ? null : entry.GetProperty("description").GetString(),
                entry.GetProperty("text").GetString(),
                entry.GetProperty("prepared").GetString(),
                entry.GetProperty("tokens").EnumerateArray().Select(t => t.GetString()).ToArray(),
                entry.GetProperty("ids").EnumerateArray().Select(t => t.GetInt64()).ToArray()));
        }

        return vectors;
    }

    /// <summary>The graph contract's illustrative example, its first vector.</summary>
    internal const string ContractExample = "(A young woman, gentle and sweet voice)Hello, world. 你好世界";

    /// <summary>The contract's ids for it (L = 19), before the appended 101.</summary>
    internal static readonly long[] ContractExampleIds =
    {
        1426, 59353, 4539, 7664, 59342, 23776, 1384, 11205, 10462, 59347, 15934, 59342, 2809, 72, 59320, 59496, 59495,
        59792, 59868,
    };

    /// <summary>One tokenizer vector.</summary>
    internal sealed record Vector(string Description, string Text, string Prepared, string[] Tokens, long[] Ids);

    /// <summary>A stand-in graph for every role, each declaring what the bundle declares, writing what <paramref name="run"/> writes.</summary>
    /// <param name="bundle">The bundle.</param>
    /// <param name="run">The run for a role, or null for one that writes zeros of the right size.</param>
    /// <returns>The graphs by role.</returns>
    internal static Dictionary<string, FakeGraph> Graphs(
        VoxCpm2Bundle bundle,
        Func<string, Func<IReadOnlyDictionary<string, OnnxTensor>, Dictionary<string, OnnxTensor>>> run = null)
    {
        Dictionary<string, FakeGraph> graphs = new Dictionary<string, FakeGraph>(StringComparer.Ordinal);
        foreach (string role in VoxCpm2Bundle.Roles)
        {
            graphs[role] = new FakeGraph(bundle.Graph(role), run?.Invoke(role));
        }

        return graphs;
    }

    /// <summary>A stand-in audio decoder: per latent frame, <paramref name="samplesPerFrame"/> samples, each the sum of channel 0 over the frame and the two before it.</summary>
    /// <param name="samplesPerFrame">Samples per latent frame.</param>
    /// <returns>The run.</returns>
    internal static Func<IReadOnlyDictionary<string, OnnxTensor>, Dictionary<string, OnnxTensor>> CausalDecoder(int samplesPerFrame)
    {
        return inputs =>
        {
            OnnxTensor latents = inputs["latents"];
            int frames = (int)latents.Shape[2];
            float[] z = latents.Floats;
            float[] audio = new float[frames * samplesPerFrame];
            for (int f = 0; f < frames; f++)
            {
                float sum = 0;
                for (int k = Math.Max(0, f - 2); k <= f; k++) sum += z[k] * (k + 1 == f ? 0.5f : 1f);
                for (int s = 0; s < samplesPerFrame; s++) audio[f * samplesPerFrame + s] = sum + s * 1e-3f;
            }

            return new Dictionary<string, OnnxTensor> { ["audio"] = OnnxTensor.FromFloats(audio, 1, 1, audio.Length) };
        };
    }
}

/// <summary>A stand-in graph: declares a bundle graph's inputs and outputs, records what it is given, and writes what it is told to.</summary>
internal sealed class FakeGraph : IOnnxModel
{
    private readonly VoxCpm2GraphInfo info;
    private readonly Func<IReadOnlyDictionary<string, OnnxTensor>, Dictionary<string, OnnxTensor>> run;

    internal FakeGraph(
        VoxCpm2GraphInfo info,
        Func<IReadOnlyDictionary<string, OnnxTensor>, Dictionary<string, OnnxTensor>> run,
        IEnumerable<OnnxValueMetadata> inputs = null)
    {
        this.info = info;
        this.run = run;
        Metadata = new OnnxModelMetadata(
            "stand-in", null, null, 8, Array.Empty<OnnxOpsetImport>(),
            (inputs ?? info.Inputs.Select(i => new OnnxValueMetadata(i.Key, i.Value, Array.Empty<OnnxDimension>()))).ToArray(),
            info.Outputs.Select(o => new OnnxValueMetadata(o.Key, o.Value, Array.Empty<OnnxDimension>())).ToArray(),
            Array.Empty<string>());
    }

    public OnnxModelMetadata Metadata { get; }

    public OnnxRunnerOptions Options { get; } = new OnnxRunnerOptions();

    internal List<IReadOnlyDictionary<string, OnnxTensor>> Calls { get; } = new List<IReadOnlyDictionary<string, OnnxTensor>>();

    internal bool Disposed { get; private set; }

    public IReadOnlyDictionary<string, OnnxTensor> Run(IReadOnlyDictionary<string, OnnxTensor> inputs)
    {
        // A copy of the dictionary, because the network refills the estimator's arrays between calls.
        Calls.Add(new Dictionary<string, OnnxTensor>(inputs));
        if (run == null) throw new InvalidOperationException($"The stand-in {info.Role} graph was not told what to write.");
        return run(inputs);
    }

    public Task<IReadOnlyDictionary<string, OnnxTensor>> RunAsync(
        IReadOnlyDictionary<string, OnnxTensor> inputs, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return Task.FromResult(Run(inputs));
    }

    public void Dispose() => Disposed = true;

    public ValueTask DisposeAsync()
    {
        Disposed = true;
        return ValueTask.CompletedTask;
    }
}

/// <summary>
/// A stand-in for VoxCPM2's networks: scripted stop logits, an estimator that returns what it is told, and a
/// record of every call, for exercising the generation loop.
/// </summary>
internal sealed class ScriptedNetwork : IVoxCpm2Network
{
    private readonly int[] stopAt;
    private readonly Func<float[], float, float[]> velocity;
    private VoxCpm2LmState prompt;

    /// <summary>Creates the network.</summary>
    /// <param name="patchValues">The values in one patch.</param>
    /// <param name="stopAt">For each attempt, the step whose stop logits say stop from then on; -1 for never. The last entry repeats.</param>
    /// <param name="velocity">The estimator's conditional and unconditional velocities for x and t, or null for noughts.</param>
    internal ScriptedNetwork(int patchValues, int[] stopAt, Func<float[], float, float[]> velocity = null)
    {
        PatchValues = patchValues;
        this.stopAt = stopAt;
        this.velocity = velocity;
    }

    public int PatchValues { get; }

    internal int Prefills { get; private set; }

    internal long[] PrefillIds { get; private set; }

    internal int Attempt { get; private set; } = -1;

    internal int Advances { get; private set; }

    internal int Estimates { get; private set; }

    internal List<float> Times { get; } = new List<float>();

    internal List<float[]> Conditions { get; } = new List<float[]>();

    internal List<float[]> AdvancedPatches { get; } = new List<float[]>();

    /// <summary>Called on entry to every prefill; a test can block here.</summary>
    internal Func<Task> OnPrefill { get; set; }

    public async Task<VoxCpm2LmState> PrefillAsync(long[] ids, CancellationToken cancellationToken)
    {
        if (OnPrefill != null) await OnPrefill();
        Prefills++;
        PrefillIds = ids;
        prompt = new VoxCpm2LmState(new float[4], new float[4], ids.Length, null);
        return prompt;
    }

    public Task<(float[] Mu, float[] StopLogits)> HeadsAsync(VoxCpm2LmState state, CancellationToken cancellationToken)
    {
        if (ReferenceEquals(state, prompt)) Attempt++;
        int step = state.Positions - prompt.Positions;
        int at = stopAt[Math.Min(Attempt, stopAt.Length - 1)];
        bool stop = at >= 0 && step >= at;
        float[] logits = stop ? new[] { -1f, 1f } : new[] { 1f, -1f };
        return Task.FromResult((new float[8], logits));
    }

    public Task<float[]> EstimateAsync(float[] x, float[] mu, float t, float[] previous, CancellationToken cancellationToken)
    {
        Estimates++;
        Times.Add(t);
        Conditions.Add((float[])previous.Clone());
        return Task.FromResult(velocity?.Invoke(x, t) ?? new float[2 * PatchValues]);
    }

    public Task<VoxCpm2LmState> AdvanceAsync(VoxCpm2LmState state, float[] patch, CancellationToken cancellationToken)
    {
        Advances++;
        AdvancedPatches.Add((float[])patch.Clone());
        return Task.FromResult(new VoxCpm2LmState(state.LmHidden, state.ResidualHidden, state.Positions + 1, null));
    }
}
