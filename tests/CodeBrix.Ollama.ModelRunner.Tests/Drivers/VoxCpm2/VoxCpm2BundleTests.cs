using System;
using System.Collections.Generic;
using System.Linq;
using System.Text.Json.Nodes;
using SilverAssertions;
using Xunit;

namespace CodeBrix.Ollama.ModelRunner.Tests;

/// <summary>
/// The VoxCPM2 bundle's metadata: the real export's <c>voxcpm2.json</c> read as the graph contract says, every
/// inconsistency refused at load, and each loaded graph held to what the metadata declares.
/// </summary>
public sealed class VoxCpm2BundleTests
{
    /// <summary>The real export's metadata reads as the contract's constants (its section 6).</summary>
    [Fact]
    public void Parse_reads_the_real_exports_constants()
    {
        //Arrange and act
        VoxCpm2Bundle bundle = VoxCpm2Fixtures.Bundle();

        //Assert
        bundle.Precision.Should().Be("int8");
        bundle.VocabularySize.Should().Be(73448);
        bundle.HiddenSize.Should().Be(2048);
        bundle.PatchSize.Should().Be(4);
        bundle.FeatureSize.Should().Be(64);
        bundle.DitConditionSize.Should().Be(2048);
        bundle.AudioStartToken.Should().Be(101);
        bundle.MaxPositions.Should().Be(8192);
        bundle.BaseLayers.Should().Be(28);
        bundle.ResidualLayers.Should().Be(8);
        bundle.KvHeads.Should().Be(2);
        bundle.HeadDim.Should().Be(128);
        bundle.InferenceTimesteps.Should().Be(10);
        bundle.CfgValue.Should().Be(2.0);
        bundle.MinLen.Should().Be(2);
        bundle.MaxLen.Should().Be(4096);
        bundle.MaxLenRatio.Should().Be(6.0);
        bundle.MaxLenOffset.Should().Be(10.0);
        bundle.RetryBadCase.Should().BeTrue();
        bundle.RetryBadCaseMaxTimes.Should().Be(3);
        bundle.RetryBadCaseRatioThreshold.Should().Be(6.0);
        bundle.Temperature.Should().Be(1.0);
        bundle.SwayCoefficient.Should().Be(1.0);
        bundle.UseCfgZeroStar.Should().BeTrue();
        bundle.CfgZeroStarEpsilon.Should().Be(1e-8);
        bundle.ZeroInitFraction.Should().Be(0.04);
        bundle.SampleRate.Should().Be(48000);
        bundle.SamplesPerLatentFrame.Should().Be(1920);
        bundle.LeftContextFrames.Should().Be(21);
        bundle.AppendTokenIds.Should().Equal(101);
        VoxCpm2Bundle.LayerName(bundle.PastKeyPattern, 27).Should().Be("past_key_values.27.key");
        VoxCpm2Bundle.LayerName(bundle.PresentValuePattern, 7).Should().Be("present.7.value");
    }

    /// <summary>Seven graphs and their seven side files are the files the bundle must carry.</summary>
    [Fact]
    public void GraphFileNames_are_the_seven_graphs_and_their_side_files()
    {
        //Arrange and act
        string[] names = VoxCpm2Fixtures.Bundle().GraphFileNames().ToArray();

        //Assert
        names.Should().HaveCount(14);
        names.Should().Contain("voxcpm2_base_lm.onnx");
        names.Should().Contain("voxcpm2_base_lm.onnx.data");
        names.Should().Contain("voxcpm2_audio_vae_decoder.onnx.data");
        names.First().Should().Be("voxcpm2_base_lm.onnx");
    }

    /// <summary>The names of the metadata changes the parser must refuse.</summary>
    public static TheoryData<string> Changes()
    {
        TheoryData<string> data = new TheoryData<string>();
        foreach (string name in Mutations.Keys) data.Add(name);
        return data;
    }

    /// <summary>Every inconsistency, and every contract this driver does not implement, is refused at load.</summary>
    [Theory]
    [MemberData(nameof(Changes))]
    public void Parse_refuses_an_inconsistent_or_unknown_bundle(string change)
    {
        //Arrange
        Action<JsonObject> mutate = Mutations[change];

        //Act
        Action act = () => VoxCpm2Fixtures.Bundle(mutate);

        //Assert
        act.Should().Throw<ModelLoadException>().WithMessage("*voxcpm2.json*");
    }

    /// <summary>A file that is not JSON is refused as such.</summary>
    [Fact]
    public void Parse_refuses_text_that_is_not_json()
    {
        //Arrange and act
        Action act = () => VoxCpm2Bundle.Parse("{ not json", "broken.json");

        //Assert
        act.Should().Throw<ModelLoadException>().WithMessage("*not JSON*");
    }

    /// <summary>A loaded graph with the declared inputs and outputs is accepted.</summary>
    [Fact]
    public void CheckGraph_accepts_the_declared_interface()
    {
        //Arrange
        VoxCpm2Bundle bundle = VoxCpm2Fixtures.Bundle();
        FakeGraph graph = new FakeGraph(bundle.Graph(VoxCpm2Bundle.BaseLmRole), null);

        //Act
        Action act = () => bundle.CheckGraph(VoxCpm2Bundle.BaseLmRole, graph.Metadata);

        //Assert
        act.Should().NotThrow();
    }

    /// <summary>A loaded graph missing an input, with an extra one, or with one of another type is refused.</summary>
    [Theory]
    [InlineData("missing")]
    [InlineData("extra")]
    [InlineData("type")]
    public void CheckGraph_refuses_a_graph_that_is_not_the_declared_one(string what)
    {
        //Arrange
        VoxCpm2Bundle bundle = VoxCpm2Fixtures.Bundle();
        VoxCpm2GraphInfo info = bundle.Graph(VoxCpm2Bundle.LocalDitRole);
        List<OnnxValueMetadata> inputs = info.Inputs
            .Select(i => new OnnxValueMetadata(i.Key, i.Value, Array.Empty<OnnxDimension>()))
            .ToList();
        switch (what)
        {
            case "missing": inputs.RemoveAll(i => i.Name == "cond"); break;
            case "extra": inputs.Add(new OnnxValueMetadata("dt", OnnxElementType.Float, Array.Empty<OnnxDimension>())); break;
            default:
                inputs.RemoveAll(i => i.Name == "t");
                inputs.Add(new OnnxValueMetadata("t", OnnxElementType.Int64, Array.Empty<OnnxDimension>()));
                break;
        }

        FakeGraph graph = new FakeGraph(info, null, inputs);

        //Act
        Action act = () => bundle.CheckGraph(VoxCpm2Bundle.LocalDitRole, graph.Metadata);

        //Assert
        act.Should().Throw<ModelLoadException>().WithMessage("*voxcpm2_local_dit.onnx*");
    }

    private static readonly Dictionary<string, Action<JsonObject>> Mutations = new Dictionary<string, Action<JsonObject>>
    {
        ["another format version"] = root => root["format"] = "codebrix.voxcpm2.v2",
        ["another kind"] = root => root["kind"] = "voxcpm",
        ["a missing graph"] = root =>
        {
            JsonArray graphs = root["graphs"].AsArray();
            graphs.Remove(graphs.Single(g => (string)g["role"] == "heads"));
        },
        ["a graph twice"] = root =>
        {
            JsonArray graphs = root["graphs"].AsArray();
            graphs.Add(JsonNode.Parse(graphs.Single(g => (string)g["role"] == "heads").ToJsonString()));
        },
        ["an unknown role"] = root => VoxCpm2Fixtures.GraphEntry(root, "heads")["role"] = "stop_head",
        ["samples per patch"] = root => root["audio"]["samples_per_patch"] = 7681,
        ["frames per patch"] = root => root["audio"]["latent_frames_per_patch"] = 5,
        ["noise distribution"] = root => root["generation"]["noise"] = "uniform",
        ["noise shape"] = root => root["generation"]["noise_shape"] = new JsonArray(1, 64, 8),
        ["a cache layout"] = root => root["kv_cache"]["layout"] = "[1, positions, num_kv_heads, head_dim]",
        ["max length"] = root => root["model"]["max_length"] = 4096,
        ["the layer count"] = root => root["kv_cache"]["graphs"]["voxcpm2_base_lm.onnx"] = 29,
        ["an extra input"] = root => VoxCpm2Fixtures.GraphEntry(root, "local_dit")["inputs"].AsArray()
            .Add(JsonNode.Parse("{\"name\":\"dt\",\"type\":\"float32\",\"dims\":[\"batch\"]}")),
        ["a missing input"] = root =>
        {
            JsonArray inputs = VoxCpm2Fixtures.GraphEntry(root, "local_dit")["inputs"].AsArray();
            inputs.Remove(inputs.Single(i => (string)i["name"] == "cond"));
        },
        ["a hidden size"] = root => root["model"]["hidden_size"] = 1024,
        ["a dit width"] = root => root["model"]["dit_hidden_size"] = 512,
        ["an input type"] = root => VoxCpm2Fixtures.GraphEntry(root, "text_embedding")["inputs"][0]["type"] = "int32",
        ["appended ids"] = root => root["tokenizer"]["append_token_ids"] = new JsonArray(101, 102),
        ["special tokens"] = root => root["tokenizer"]["add_special_tokens"] = true,
        ["tokenizer files"] = root => root["tokenizer"]["files"] = new JsonArray("tokenizer.json"),
        ["audio start outside the vocabulary"] = root => root["model"]["audio_start_token"] = 73448,
        ["a negative min_len"] = root => root["generation"]["min_len"] = -1,
        ["a shared file"] = root => VoxCpm2Fixtures.GraphEntry(root, "heads")["data"] = "voxcpm2_base_lm.onnx.data",
    };
}
