using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using SilverAssertions;
using Xunit;

namespace CodeBrix.Ollama.ModelRunner.Tests;

/// <summary>
/// VoxCPM2's networks over stand-in graphs with the real bundle's interfaces: what each graph is given - the
/// empty caches of the prompt, the unquantized hidden states and zero audio embeddings the residual LM gets in
/// the prompt, the patch transposed for the local encoder, the caches fed back as the very tensors returned, the
/// FSQ output driving the next patch, and the guidance batch of two.
/// </summary>
public sealed class VoxCpm2GraphNetworkTests
{
    private const int H = 2048;

    /// <summary>The prompt goes through the embedding and both LMs with empty caches; the last rows drive the first patch.</summary>
    [Fact]
    public async Task PrefillAsync_runs_the_prompt_through_both_models_with_empty_caches()
    {
        //Arrange
        VoxCpm2Bundle bundle = VoxCpm2Fixtures.Bundle();
        Dictionary<string, FakeGraph> graphs = VoxCpm2Fixtures.Graphs(bundle, role => Writer(bundle, role));
        VoxCpm2GraphNetwork network = new VoxCpm2GraphNetwork(bundle, new VoxCpm2Graphs(graphs.ToDictionary(g => g.Key, g => (IOnnxModel)g.Value)));
        long[] ids = { 3, 4, 101 };

        //Act
        VoxCpm2LmState state = await network.PrefillAsync(ids, CancellationToken.None);

        //Assert
        FakeGraph embedding = graphs[VoxCpm2Bundle.TextEmbeddingRole];
        embedding.Calls.Single()["input_ids"].Int64s.Should().Equal(ids);
        embedding.Calls.Single()["input_ids"].Shape.Should().Equal(1L, 3L);

        IReadOnlyDictionary<string, OnnxTensor> baseCall = graphs[VoxCpm2Bundle.BaseLmRole].Calls.Single();
        baseCall["inputs_embeds"].Shape.Should().Equal(1L, 3L, H);
        baseCall.Should().HaveCount(1 + 2 * 28);
        baseCall["past_key_values.27.value"].Shape.Should().Equal(1L, 2L, 0L, 128L);

        IReadOnlyDictionary<string, OnnxTensor> residualCall = graphs[VoxCpm2Bundle.ResidualLmRole].Calls.Single();
        residualCall["lm_hidden_states"].Floats[2 * H].Should().Be(Mark(VoxCpm2Bundle.BaseLmRole, "hidden_states", 2));
        residualCall["audio_embeds"].Floats.Should().OnlyContain(v => v == 0f);
        residualCall["audio_embeds"].Shape.Should().Equal(1L, 3L, H);
        residualCall.Should().HaveCount(2 + 2 * 8);

        state.Positions.Should().Be(3);
        state.LmHidden.Should().HaveCount(H);
        state.LmHidden[0].Should().Be(Mark(VoxCpm2Bundle.BaseLmRole, "hidden_states", 2));
        state.ResidualHidden[0].Should().Be(Mark(VoxCpm2Bundle.ResidualLmRole, "hidden_states", 2));
    }

    /// <summary>
    /// A step transposes the channel-major patch to frame-major for the local encoder, feeds the caches back as the
    /// very tensors the previous call returned, and drives the next patch with the FSQ output.
    /// </summary>
    [Fact]
    public async Task AdvanceAsync_transposes_the_patch_and_feeds_the_caches_back()
    {
        //Arrange
        VoxCpm2Bundle bundle = VoxCpm2Fixtures.Bundle();
        Dictionary<string, FakeGraph> graphs = VoxCpm2Fixtures.Graphs(bundle, role => Writer(bundle, role));
        VoxCpm2GraphNetwork network = new VoxCpm2GraphNetwork(bundle, new VoxCpm2Graphs(graphs.ToDictionary(g => g.Key, g => (IOnnxModel)g.Value)));
        VoxCpm2LmState prompt = await network.PrefillAsync(new long[] { 3, 4, 101 }, CancellationToken.None);
        float[] patch = Enumerable.Range(0, 256).Select(i => (float)i).ToArray(); // value = channel * 4 + frame

        //Act
        VoxCpm2LmState next = await network.AdvanceAsync(prompt, patch, CancellationToken.None);

        //Assert
        OnnxTensor features = graphs[VoxCpm2Bundle.LocalEncoderRole].Calls.Single()["audio_features"];
        features.Shape.Should().Equal(1L, 4L, 64L);
        features.Floats[0 * 64 + 5].Should().Be(5 * 4 + 0);   // frame 0, channel 5
        features.Floats[3 * 64 + 1].Should().Be(1 * 4 + 3);   // frame 3, channel 1

        IReadOnlyDictionary<string, OnnxTensor> step = graphs[VoxCpm2Bundle.BaseLmRole].Calls[1];
        step["inputs_embeds"].Shape.Should().Equal(1L, 1L, H);
        step["inputs_embeds"].Floats[0].Should().Be(Mark(VoxCpm2Bundle.LocalEncoderRole, "audio_embeds", 0));
        step["past_key_values.0.key"].Shape.Should().Equal(1L, 2L, 3L, 128L);

        IReadOnlyDictionary<string, OnnxTensor> residual = graphs[VoxCpm2Bundle.ResidualLmRole].Calls[1];
        residual["lm_hidden_states"].Floats[0].Should().Be(Mark(VoxCpm2Bundle.BaseLmRole, "fsq_hidden_states", 0));
        residual["audio_embeds"].Floats[0].Should().Be(Mark(VoxCpm2Bundle.LocalEncoderRole, "audio_embeds", 0));
        residual["past_key_values.7.value"].Shape.Should().Equal(1L, 2L, 3L, 128L);

        next.Positions.Should().Be(4);
        next.LmHidden[0].Should().Be(Mark(VoxCpm2Bundle.BaseLmRole, "fsq_hidden_states", 0));
        next.ResidualHidden[0].Should().Be(Mark(VoxCpm2Bundle.ResidualLmRole, "hidden_states", 0));

        // A second step gets the first step's present tensors themselves.
        await network.AdvanceAsync(next, patch, CancellationToken.None);
        IReadOnlyDictionary<string, OnnxTensor> second = graphs[VoxCpm2Bundle.BaseLmRole].Calls[2];
        second["past_key_values.5.key"].Shape.Should().Equal(1L, 2L, 4L, 128L);
    }

    /// <summary>The estimator gets the guidance batch: the same x, t and previous patch twice, mu then noughts.</summary>
    [Fact]
    public async Task EstimateAsync_builds_the_guidance_batch_of_two()
    {
        //Arrange
        VoxCpm2Bundle bundle = VoxCpm2Fixtures.Bundle();
        Dictionary<string, FakeGraph> graphs = VoxCpm2Fixtures.Graphs(bundle, role => Writer(bundle, role));
        VoxCpm2GraphNetwork network = new VoxCpm2GraphNetwork(bundle, new VoxCpm2Graphs(graphs.ToDictionary(g => g.Key, g => (IOnnxModel)g.Value)));
        float[] x = Enumerable.Range(0, 256).Select(i => i * 0.5f).ToArray();
        float[] mu = Enumerable.Range(0, 2048).Select(i => 1f + i).ToArray();
        float[] previous = Enumerable.Range(0, 256).Select(i => -i * 1f).ToArray();

        //Act
        float[] velocity = await network.EstimateAsync(x, mu, 0.5f, previous, CancellationToken.None);

        //Assert
        IReadOnlyDictionary<string, OnnxTensor> call = graphs[VoxCpm2Bundle.LocalDitRole].Calls.Single();
        call["x"].Shape.Should().Equal(2L, 64L, 4L);
        call["x"].Floats.Should().Equal(x.Concat(x));
        call["mu"].Shape.Should().Equal(2L, 2048L);
        call["mu"].Floats.Should().Equal(mu.Concat(new float[2048]));
        call["t"].Floats.Should().Equal(0.5f, 0.5f);
        call["cond"].Floats.Should().Equal(previous.Concat(previous));
        velocity.Should().HaveCount(512);
    }

    /// <summary>A graph that writes the wrong amount is an inference failure, named.</summary>
    [Fact]
    public async Task A_graph_that_writes_the_wrong_size_is_refused()
    {
        //Arrange
        VoxCpm2Bundle bundle = VoxCpm2Fixtures.Bundle();
        Dictionary<string, FakeGraph> graphs = VoxCpm2Fixtures.Graphs(bundle, role => role == VoxCpm2Bundle.HeadsRole
            ? _ => new Dictionary<string, OnnxTensor>
            {
                ["dit_mu"] = OnnxTensor.FromFloats(new float[2048], 1, 2048),
                ["stop_logits"] = OnnxTensor.FromFloats(new float[3], 1, 3),
            }
            : Writer(bundle, role));
        VoxCpm2GraphNetwork network = new VoxCpm2GraphNetwork(bundle, new VoxCpm2Graphs(graphs.ToDictionary(g => g.Key, g => (IOnnxModel)g.Value)));

        //Act
        Func<Task> act = () => network.HeadsAsync(new VoxCpm2LmState(new float[H], new float[H], 1, null), CancellationToken.None);

        //Assert
        await act.Should().ThrowAsync<InferenceException>().WithMessage("*heads*stop_logits*");
    }

    /// <summary>A distinct value for each graph's output and row, so a test can tell which output went where.</summary>
    internal static float Mark(string role, string output, int row) =>
        (Math.Abs(role.GetHashCode() ^ output.GetHashCode()) % 1000) + row * 0.001f + 1f;

    /// <summary>A stand-in run that writes every output of a graph at the size the inputs imply, rows marked.</summary>
    internal static Func<IReadOnlyDictionary<string, OnnxTensor>, Dictionary<string, OnnxTensor>> Writer(VoxCpm2Bundle bundle, string role)
    {
        return inputs =>
        {
            Dictionary<string, OnnxTensor> outputs = new Dictionary<string, OnnxTensor>();
            switch (role)
            {
                case VoxCpm2Bundle.TextEmbeddingRole:
                {
                    int n = (int)inputs["input_ids"].Shape[1];
                    outputs["inputs_embeds"] = Rows(role, "inputs_embeds", n, H, 1, n, H);
                    break;
                }

                case VoxCpm2Bundle.BaseLmRole:
                case VoxCpm2Bundle.ResidualLmRole:
                {
                    string first = role == VoxCpm2Bundle.BaseLmRole ? "inputs_embeds" : "lm_hidden_states";
                    int n = (int)inputs[first].Shape[1];
                    int past = (int)inputs["past_key_values.0.key"].Shape[2];
                    outputs["hidden_states"] = Rows(role, "hidden_states", n, H, 1, n, H);
                    if (role == VoxCpm2Bundle.BaseLmRole) outputs["fsq_hidden_states"] = Rows(role, "fsq_hidden_states", n, H, 1, n, H);
                    int layers = role == VoxCpm2Bundle.BaseLmRole ? bundle.BaseLayers : bundle.ResidualLayers;
                    for (int l = 0; l < layers; l++)
                    {
                        long count = 2L * (past + n) * 128;
                        outputs[$"present.{l}.key"] = OnnxTensor.FromFloats(new float[count], 1, 2, past + n, 128);
                        outputs[$"present.{l}.value"] = OnnxTensor.FromFloats(new float[count], 1, 2, past + n, 128);
                    }

                    break;
                }

                case VoxCpm2Bundle.LocalEncoderRole:
                    outputs["audio_embeds"] = Rows(role, "audio_embeds", 1, H, 1, H);
                    break;

                case VoxCpm2Bundle.LocalDitRole:
                    outputs["velocity"] = OnnxTensor.FromFloats(new float[512], 2, 64, 4);
                    break;

                case VoxCpm2Bundle.HeadsRole:
                    outputs["dit_mu"] = OnnxTensor.FromFloats(new float[2048], 1, 2048);
                    outputs["stop_logits"] = OnnxTensor.FromFloats(new[] { 1f, 0f }, 1, 2);
                    break;

                default:
                {
                    int frames = (int)inputs["latents"].Shape[2];
                    outputs["audio"] = OnnxTensor.FromFloats(new float[frames * 1920], 1, 1, frames * 1920);
                    break;
                }
            }

            return outputs;
        };
    }

    private static OnnxTensor Rows(string role, string output, int rows, int width, params long[] shape)
    {
        float[] values = new float[rows * width];
        for (int r = 0; r < rows; r++)
        {
            for (int i = 0; i < width; i++) values[r * width + i] = Mark(role, output, r);
        }

        return OnnxTensor.FromFloats(values, shape);
    }
}
