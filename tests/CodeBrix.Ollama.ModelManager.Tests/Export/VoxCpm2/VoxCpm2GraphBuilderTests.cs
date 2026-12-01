using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using CodeBrix.Ollama.Core;
using SilverAssertions;
using Xunit;

namespace CodeBrix.Ollama.ModelManager.Tests;

/// <summary>
/// Holds the six transformer-side VoxCPM2 graphs to their contract without running them: every input and output
/// by name, type and dimension; the operator sets; exactly which operators each graph uses, all of them ones the
/// managed interpreter implements; every attribute of the attention, the quantized linears and the slices; the
/// packing of the query, key and value weights; the rotary caches and the folded time constant against values
/// worked out independently; that every initializer is read and every value defined before it is read; and that
/// every weight of the checkpoint is used by exactly the graphs that need it.
/// </summary>
public sealed class VoxCpm2GraphBuilderTests
{
    /// <summary>The operators the managed interpreter implements, by name.</summary>
    internal static readonly HashSet<string> InterpreterOperators = new HashSet<string>(StringComparer.Ordinal)
    {
        "Add", "Cast", "Concat", "Constant", "ConstantOfShape", "Conv", "ConvTranspose", "Cos", "Div",
        "DynamicQuantizeLinear", "Elu", "Equal", "Erf", "Expand", "FusedMatMul", "Gather", "Greater",
        "GroupQueryAttention", "Identity", "LayerNormalization", "MatMulInteger", "MatMul", "MatMulNBits", "Mul",
        "Neg", "Pow", "Range", "ReduceMean", "ReduceSum", "Reshape", "Shape", "Sigmoid",
        "SimplifiedLayerNormalization", "Sin", "SkipSimplifiedLayerNormalization", "Slice", "Softmax", "Sqrt", "Sub",
        "Tanh", "Transpose", "Trilu", "Unsqueeze", "Where"
    };

    private static readonly HashSet<string> ContribOperators = new HashSet<string>(StringComparer.Ordinal)
    {
        "GroupQueryAttention", "MatMulNBits", "SkipSimplifiedLayerNormalization"
    };

    private static VoxCpm2Config Tiny() => VoxCpm2Config.Parse(VoxCpm2TestModel.TinyConfigJson(), "tiny");

    [Fact]
    public async Task BuildBaseLm_declares_the_cache_and_both_outputs()
    {
        //Act
        OnnxModelProto model = await BuildAsync("base_lm", VoxCpm2LinearFormat.Int8);

        //Assert
        model.Graph.Inputs.Select(Describe).Should().Equal(
            "inputs_embeds float [1, sequence_length, 64]",
            "past_key_values.0.key float [1, 2, past_sequence_length, 16]",
            "past_key_values.0.value float [1, 2, past_sequence_length, 16]",
            "past_key_values.1.key float [1, 2, past_sequence_length, 16]",
            "past_key_values.1.value float [1, 2, past_sequence_length, 16]");
        model.Graph.Outputs.Select(Describe).Should().Equal(
            "hidden_states float [1, sequence_length, 64]",
            "fsq_hidden_states float [1, sequence_length, 64]",
            "present.0.key float [1, 2, total_sequence_length, 16]",
            "present.0.value float [1, 2, total_sequence_length, 16]",
            "present.1.key float [1, 2, total_sequence_length, 16]",
            "present.1.value float [1, 2, total_sequence_length, 16]");
        model.OpsetImports.Select(set => set.Domain + ":" + set.Version).Should().Equal(":17", "com.microsoft:1");
        model.IrVersion.Should().Be(8);
    }

    [Fact]
    public async Task BuildBaseLm_uses_one_rotary_causal_attention_per_layer_over_the_packed_projection()
    {
        //Act
        OnnxModelProto model = await BuildAsync("base_lm", VoxCpm2LinearFormat.Int8);

        //Assert
        OnnxNodeProto[] attention = Nodes(model, "GroupQueryAttention");
        attention.Should().HaveCount(2);
        OnnxNodeProto first = attention[0];
        first.Domain.Should().Be("com.microsoft");
        Ints(first).Should().Equal(new Dictionary<string, long>
        {
            ["do_rotary"] = 1, ["kv_num_heads"] = 2, ["num_heads"] = 4, ["rotary_interleaved"] = 0
        });
        first.Inputs.Should().Equal("base_lm.layers.0.self_attn.qkv_proj.MatMulNBits_output", "", "",
            "past_key_values.0.key", "past_key_values.0.value", "base_lm.attention_lengths.seqlens_k.Cast_output",
            "base_lm.attention_lengths.total.Cast_output", "base_lm.rope.cos_cache", "base_lm.rope.sin_cache");
        first.Outputs.Should().Equal("base_lm.layers.0.self_attn.GroupQueryAttention_output", "present.0.key",
            "present.0.value");
    }

    [Fact]
    public async Task BuildBaseLm_quantizes_every_stack_linear_with_eight_bit_blocks_of_thirty_two()
    {
        //Act
        OnnxModelProto model = await BuildAsync("base_lm", VoxCpm2LinearFormat.Int8);

        //Assert
        OnnxNodeProto[] linears = Nodes(model, "MatMulNBits");
        linears.Should().HaveCount(10);
        linears.Select(node => node.Name).Take(5).Should().Equal(
            "base_lm.layers.0.self_attn.qkv_proj.MatMulNBits", "base_lm.layers.0.self_attn.o_proj.MatMulNBits",
            "base_lm.layers.0.mlp.gate_proj.MatMulNBits", "base_lm.layers.0.mlp.up_proj.MatMulNBits",
            "base_lm.layers.0.mlp.down_proj.MatMulNBits");
        Ints(linears[0]).Should().Equal(new Dictionary<string, long>
        {
            ["K"] = 64, ["N"] = 128, ["bits"] = 8, ["block_size"] = 32
        });
        Ints(linears[4]).Should().Equal(new Dictionary<string, long>
        {
            ["K"] = 80, ["N"] = 64, ["bits"] = 8, ["block_size"] = 32
        });
        model.Graph.FindInitializer(linears[0].Inputs[1]).Dimensions.Should().Equal(128, 2, 32);
        model.Graph.FindInitializer(linears[0].Inputs[1]).DataType.Should().Be((int)OnnxTensorDataType.UInt8);
        model.Graph.FindInitializer(linears[0].Inputs[2]).Dimensions.Should().Equal(128, 2);
        model.Graph.FindInitializer(linears[4].Inputs[1]).Dimensions.Should().Equal(64, 3, 32);
        linears.Should().OnlyContain(node => node.Inputs.Count == 3, "no zero point is stored: the format is symmetric");
    }

    [Fact]
    public async Task BuildBaseLm_packs_the_query_key_and_value_rows_in_that_order()
    {
        //Arrange
        VoxCpm2MemoryWeights weights = VoxCpm2MemoryWeights.Model();
        float[] packedWeight = weights.Peek("base_lm.layers.1.self_attn.q_proj.weight")
            .Concat(weights.Peek("base_lm.layers.1.self_attn.k_proj.weight"))
            .Concat(weights.Peek("base_lm.layers.1.self_attn.v_proj.weight")).ToArray();
        var expected = new byte[128 * 2 * 32];
        var expectedScales = new float[128 * 2];
        VoxCpm2BlockQuantizer.Quantize(packedWeight, 128, 64, expected, 0, expectedScales, 0);

        //Act
        OnnxModelProto quantized = await BuildAsync("base_lm", VoxCpm2LinearFormat.Int8, weights);
        OnnxModelProto full = await BuildAsync("base_lm", VoxCpm2LinearFormat.Float32);

        //Assert
        quantized.Graph.FindInitializer("base_lm.layers.1.self_attn.qkv_proj.MatMulNBits.B").RawData
            .Should().Equal(expected);
        Floats(quantized.Graph.FindInitializer("base_lm.layers.1.self_attn.qkv_proj.MatMulNBits.scales"))
            .Should().Equal(expectedScales);
        OnnxTensorProto transposed = full.Graph.FindInitializer("base_lm.layers.1.self_attn.qkv_proj.weight.transposed");
        transposed.Dimensions.Should().Equal(64, 128);
        float[] values = Floats(transposed);
        for (int n = 0; n < 128; n++)
        {
            for (int k = 0; k < 64; k++)
            {
                values[(k * 128) + n].Should().Be(packedWeight[(n * 64) + k]);
            }
        }

        Nodes(full, "MatMulNBits").Should().BeEmpty();
        full.OpsetImports.Should().HaveCount(2, "the attention and the norms are still contributed operators");
    }

    [Fact]
    public async Task BuildBaseLm_rounds_the_scalar_quantizer_halves_to_even_with_the_float_constant()
    {
        //Act
        OnnxModelProto model = await BuildAsync("base_lm", VoxCpm2LinearFormat.Int8);

        //Assert - tanh, * 9, + 1.5 * 2^23, - 1.5 * 2^23, / 9, then out_proj into fsq_hidden_states.
        string[] path = model.Graph.Nodes.SkipWhile(node => node.Name != "fsq_layer.Tanh").Select(node => node.OpType)
            .ToArray();
        path.Should().Equal("Tanh", "Mul", "Add", "Sub", "Div", "MatMul", "Add");
        Scalar(model, "fsq_layer.scale").Should().Be(9f);
        Scalar(model, "fsq_layer.round_constant").Should().Be(12582912f);
        model.Graph.Nodes.Last().Outputs.Should().Equal("fsq_hidden_states");
        model.Graph.FindInitializer("fsq_layer.in_proj.weight.transposed").Dimensions.Should().Equal(64, 16);
    }

    [Fact]
    public async Task BuildBaseLm_carries_the_longrope_caches_for_every_cached_position()
    {
        //Act
        OnnxModelProto model = await BuildAsync("base_lm", VoxCpm2LinearFormat.Int8);

        //Assert - [max_length, head / 2]: cos(p * (1 / f_i) * 10000^(-2i / 16)), the factors being 1 + i / 2.
        OnnxTensorProto cosine = model.Graph.FindInitializer("base_lm.rope.cos_cache");
        OnnxTensorProto sine = model.Graph.FindInitializer("base_lm.rope.sin_cache");
        cosine.Dimensions.Should().Equal(32, 8);
        float[] cos = Floats(cosine);
        float[] sin = Floats(sine);
        foreach (int p in new[] { 0, 1, 7, 31 })
        {
            for (int i = 0; i < 8; i++)
            {
                double angle = p / (1.0 + (0.5 * i)) * Math.Pow(10000, -2.0 * i / 16);
                cos[(p * 8) + i].Should().BeApproximately((float)Math.Cos(angle), 2e-6f);
                sin[(p * 8) + i].Should().BeApproximately((float)Math.Sin(angle), 2e-6f);
            }
        }
    }

    [Fact]
    public async Task BuildResidualLm_has_no_rotary_embedding_and_fuses_its_two_inputs_first()
    {
        //Act
        OnnxModelProto model = await BuildAsync("residual_lm", VoxCpm2LinearFormat.Int8);

        //Assert
        model.Graph.Inputs.Select(input => input.Name).Take(3).Should().Equal("lm_hidden_states", "audio_embeds",
            "past_key_values.0.key");
        OnnxNodeProto concat = model.Graph.Nodes[0];
        concat.Name.Should().Be("fusion_concat_proj.Concat");
        concat.Inputs.Should().Equal("lm_hidden_states", "audio_embeds");
        Ints(concat)["axis"].Should().Be(-1);
        model.Graph.FindInitializer("fusion_concat_proj.weight.transposed").Dimensions.Should().Equal(128, 64);
        OnnxNodeProto[] attention = Nodes(model, "GroupQueryAttention");
        attention.Should().HaveCount(2);
        attention.Should().OnlyContain(node => node.Inputs.Count == 7);
        Ints(attention[0])["do_rotary"].Should().Be(0);
        Ints(attention[0]).Should().NotContainKey("rotary_interleaved");
        model.Graph.Initializers.Should().NotContain(tensor => tensor.Name.Contains("rope", StringComparison.Ordinal));
        model.Graph.Outputs.Select(output => output.Name).First().Should().Be("hidden_states");
    }

    [Fact]
    public async Task BuildLocalEncoder_is_bidirectional_and_returns_the_class_tokens_projection()
    {
        //Act
        OnnxModelProto model = await BuildAsync("local_encoder", VoxCpm2LinearFormat.Int8);

        //Assert
        model.Graph.Inputs.Select(Describe).Should().Equal("audio_features float [patches, 2, 8]");
        model.Graph.Outputs.Select(Describe).Should().Equal("audio_embeds float [patches, 64]");
        OnnxNodeProto[] attention = Nodes(model, "GroupQueryAttention");
        attention.Should().OnlyContain(node => Ints(node)["causal"] == 0 && Ints(node)["do_rotary"] == 1);
        attention.Should().OnlyContain(node => node.Inputs[3] == "" && node.Inputs[4] == "");
        model.Graph.FindInitializer("feat_encoder.encoder.rope.cos_cache").Dimensions.Should().Equal(3, 8);
        model.Graph.FindInitializer("feat_encoder.special_token").Dimensions.Should().Equal(1, 1, 32);
        OnnxNodeProto cls = model.Graph.Nodes.Single(node => node.Name == "feat_encoder.cls.Gather");
        Ints(cls)["axis"].Should().Be(1);
        model.Graph.FindInitializer("feat_encoder.cls_index").Dimensions.Should().BeEmpty();
        Ints(Nodes(model, "MatMulNBits")[0])["N"].Should().Be(128, "four query heads of 16 and two key-value pairs");
        Ints(Nodes(model, "MatMulNBits")[1])["K"].Should().Be(64, "the output projection reads all query heads");
    }

    [Fact]
    public async Task BuildLocalDit_lays_out_the_sequence_and_slices_the_noisy_patch()
    {
        //Act
        OnnxModelProto model = await BuildAsync("local_dit", VoxCpm2LinearFormat.Int8);

        //Assert
        model.Graph.Inputs.Select(Describe).Should().Equal("x float [batch, 8, 2]", "mu float [batch, 64]",
            "t float [batch]", "cond float [batch, 8, 2]");
        model.Graph.Outputs.Select(Describe).Should().Equal("velocity float [batch, 8, 2]");
        OnnxNodeProto concat = model.Graph.Nodes.Single(node => node.Name == "feat_decoder.estimator.Concat");
        concat.Inputs.Should().Equal("feat_decoder.estimator.mu.Reshape_output",
            "feat_decoder.estimator.t_token.Unsqueeze_output", "feat_decoder.estimator.cond_proj.Add_output",
            "feat_decoder.estimator.in_proj.Add_output");
        Int64s(model, "feat_decoder.estimator.mu_shape").Should().Equal(0, 2, 32);
        Int64s(model, "feat_decoder.estimator.slice_starts").Should().Equal(5);
        Int64s(model, "feat_decoder.estimator.slice_ends").Should().Equal(7);
        model.Graph.FindInitializer("feat_decoder.estimator.decoder.rope.cos_cache").Dimensions.Should().Equal(7, 8);
        Nodes(model, "GroupQueryAttention").Should().OnlyContain(node => Ints(node)["causal"] == 0);
    }

    [Fact]
    public async Task BuildLocalDit_folds_the_constant_delta_time_embedding_from_sinus_of_nought()
    {
        //Arrange - delta_time_mlp(sinus(0)) worked out here: sinus(0) is 16 noughts then 16 ones.
        VoxCpm2MemoryWeights weights = VoxCpm2MemoryWeights.Model();
        const string module = "feat_decoder.estimator.delta_time_mlp";
        double[] input = Enumerable.Repeat(0.0, 16).Concat(Enumerable.Repeat(1.0, 16)).ToArray();
        double[] hidden = Linear(weights.Peek(module + ".linear_1.weight"), weights.Peek(module + ".linear_1.bias"),
            input).Select(value => value / (1 + Math.Exp(-value))).ToArray();
        double[] expected = Linear(weights.Peek(module + ".linear_2.weight"), weights.Peek(module + ".linear_2.bias"),
            hidden);

        //Act
        OnnxModelProto model = await BuildAsync("local_dit", VoxCpm2LinearFormat.Int8, weights);

        //Assert
        float[] constant = Floats(model.Graph.FindInitializer("feat_decoder.estimator.delta_time_mlp.constant"));
        constant.Should().HaveCount(32);
        for (int i = 0; i < 32; i++)
        {
            constant[i].Should().BeApproximately((float)expected[i], 1e-6f);
        }

        float[] frequencies = Floats(model.Graph.FindInitializer("feat_decoder.estimator.time_embeddings.frequencies"));
        frequencies.Should().HaveCount(16);
        frequencies[0].Should().Be(1f);
        frequencies[15].Should().BeApproximately((float)Math.Exp(-Math.Log(10000)), 1e-9f);
        Scalar(model, "feat_decoder.estimator.time_embeddings.scale").Should().Be(1000f);
    }

    [Fact]
    public async Task BuildHeads_writes_the_conditioning_and_the_stop_logits()
    {
        //Act
        OnnxModelProto model = await BuildAsync("heads", VoxCpm2LinearFormat.Int8);

        //Assert
        model.Graph.Inputs.Select(Describe).Should().Equal("lm_hidden float [batch, 64]",
            "residual_hidden float [batch, 64]");
        model.Graph.Outputs.Select(Describe).Should().Equal("dit_mu float [batch, 64]", "stop_logits float [batch, 2]");
        model.Graph.Nodes.Single(node => node.Name == "dit_hidden.Concat").Inputs
            .Should().Equal("lm_to_dit_proj.Add_output", "res_to_dit_proj.Add_output");
        model.Graph.Nodes.Last().Name.Should().Be("stop_head.MatMul", "the stop head has no bias");
        model.OpsetImports.Should().HaveCount(1);
    }

    [Fact]
    public async Task BuildTextEmbedding_is_one_gather_over_the_unscaled_table()
    {
        //Arrange
        VoxCpm2MemoryWeights weights = VoxCpm2MemoryWeights.Model();

        //Act
        OnnxModelProto model = await BuildAsync("text_embedding", VoxCpm2LinearFormat.Int8, weights);

        //Assert
        model.Graph.Inputs.Select(Describe).Should().Equal("input_ids int64 [1, sequence_length]");
        model.Graph.Outputs.Select(Describe).Should().Equal("inputs_embeds float [1, sequence_length, 64]");
        model.Graph.Nodes.Select(node => node.OpType).Should().Equal("Gather");
        Floats(model.Graph.FindInitializer("base_lm.embed_tokens.weight"))
            .Should().Equal(weights.Peek("base_lm.embed_tokens.weight"));
    }

    [Theory]
    [InlineData("text_embedding")]
    [InlineData("base_lm")]
    [InlineData("residual_lm")]
    [InlineData("local_encoder")]
    [InlineData("local_dit")]
    [InlineData("heads")]
    public async Task Every_graph_uses_only_interpreter_operators_and_reads_every_initializer(string graph)
    {
        foreach (VoxCpm2LinearFormat format in new[] { VoxCpm2LinearFormat.Int8, VoxCpm2LinearFormat.Float32 })
        {
            //Act
            OnnxModelProto model = await BuildAsync(graph, format);

            //Assert
            RequireWellFormed(model);
        }
    }

    [Fact]
    public async Task The_six_graphs_together_read_every_weight_of_the_checkpoint()
    {
        //Arrange
        VoxCpm2MemoryWeights weights = VoxCpm2MemoryWeights.Model();

        //Act
        foreach (string graph in new[] { "text_embedding", "base_lm", "residual_lm", "local_encoder", "local_dit", "heads" })
        {
            await BuildAsync(graph, VoxCpm2LinearFormat.Int8, weights);
        }

        //Assert
        weights.Names.Except(weights.Read).Should().BeEmpty();
    }

    [Fact]
    public async Task The_same_weights_always_write_the_same_graph()
    {
        //Act
        OnnxModelProto first = await BuildAsync("local_dit", VoxCpm2LinearFormat.Int8);
        OnnxModelProto second = await BuildAsync("local_dit", VoxCpm2LinearFormat.Int8);

        //Assert
        OnnxModel.FromProto(first, null).Serialize().Should().Equal(OnnxModel.FromProto(second, null).Serialize());
    }

    internal static async Task<OnnxModelProto> BuildAsync(string graph, VoxCpm2LinearFormat format,
        VoxCpm2MemoryWeights weights = null)
    {
        var builder = new VoxCpm2TransformerGraphBuilder(Tiny(), weights ?? VoxCpm2MemoryWeights.Model(), format);
        await using VoxCpm2GraphWriter writer = VoxCpm2GraphWriter.Create("voxcpm2_" + graph, graph, null, null);
        CancellationToken token = TestContext.Current.CancellationToken;
        switch (graph)
        {
            case "text_embedding": await builder.BuildTextEmbeddingAsync(writer, token); break;
            case "base_lm": await builder.BuildBaseLmAsync(writer, token); break;
            case "residual_lm": await builder.BuildResidualLmAsync(writer, token); break;
            case "local_encoder": await builder.BuildLocalEncoderAsync(writer, token); break;
            case "local_dit": await builder.BuildLocalDitAsync(writer, token); break;
            default: await builder.BuildHeadsAsync(writer, token); break;
        }

        return writer.Finish("1.2.3.4");
    }

    /// <summary>
    /// Walks a graph in order and holds it to what a runtime needs: every operator one the interpreter implements,
    /// in its proper domain; every input defined before it is read; every initializer read; every output written.
    /// </summary>
    internal static void RequireWellFormed(OnnxModelProto model)
    {
        var defined = new HashSet<string>(StringComparer.Ordinal);
        foreach (OnnxValueInfoProto input in model.Graph.Inputs)
        {
            defined.Add(input.Name);
        }

        foreach (OnnxTensorProto initializer in model.Graph.Initializers)
        {
            defined.Add(initializer.Name).Should().BeTrue("initializer " + initializer.Name + " is unique");
        }

        var read = new HashSet<string>(StringComparer.Ordinal);
        foreach (OnnxNodeProto node in model.Graph.Nodes)
        {
            InterpreterOperators.Should().Contain(node.OpType);
            (node.Domain ?? string.Empty).Should().Be(ContribOperators.Contains(node.OpType) ? "com.microsoft" : "",
                node.OpType + " lives in its own domain");
            foreach (string input in node.Inputs.Where(input => input.Length > 0))
            {
                defined.Should().Contain(input, node.Name + " reads " + input);
                read.Add(input);
            }

            foreach (string output in node.Outputs.Where(output => output.Length > 0))
            {
                defined.Add(output).Should().BeTrue(output + " is written once");
            }
        }

        model.Graph.Initializers.Select(tensor => tensor.Name).Should().OnlyContain(name => read.Contains(name));
        model.Graph.Outputs.Select(output => output.Name).Should().OnlyContain(name => defined.Contains(name));
    }

    internal static OnnxNodeProto[] Nodes(OnnxModelProto model, string opType)
        => model.Graph.Nodes.Where(node => node.OpType == opType).ToArray();

    internal static Dictionary<string, long> Ints(OnnxNodeProto node)
        => node.Attributes.Where(attribute => attribute.Int.HasValue)
            .ToDictionary(attribute => attribute.Name, attribute => attribute.Int.Value);

    internal static string Describe(OnnxValueInfoProto value)
    {
        OnnxTensorTypeProto tensor = value.Type.TensorType;
        string type = (OnnxTensorDataType)tensor.ElementType switch
        {
            OnnxTensorDataType.Float => "float",
            OnnxTensorDataType.Int64 => "int64",
            _ => tensor.ElementType.ToString()
        };
        IEnumerable<string> dims = tensor.Shape.Dimensions.Select(dimension =>
            dimension.DimensionParameter ?? dimension.DimensionValue.ToString());
        return value.Name + " " + type + " [" + string.Join(", ", dims) + "]";
    }

    internal static float[] Floats(OnnxTensorProto tensor)
    {
        var values = new float[tensor.RawData.Length / sizeof(float)];
        for (int i = 0; i < values.Length; i++)
        {
            values[i] = BinaryPrimitives.ReadSingleLittleEndian(tensor.RawData.AsSpan(i * sizeof(float)));
        }

        return values;
    }

    internal static long[] Int64s(OnnxModelProto model, string name)
    {
        byte[] raw = model.Graph.FindInitializer(name).RawData;
        return Enumerable.Range(0, raw.Length / 8)
            .Select(i => BinaryPrimitives.ReadInt64LittleEndian(raw.AsSpan(i * 8))).ToArray();
    }

    internal static float Scalar(OnnxModelProto model, string name)
    {
        OnnxTensorProto tensor = model.Graph.FindInitializer(name);
        tensor.Dimensions.Should().BeEmpty();
        return BinaryPrimitives.ReadSingleLittleEndian(tensor.RawData);
    }

    private static double[] Linear(float[] weight, float[] bias, double[] input)
    {
        var output = new double[bias.Length];
        for (int n = 0; n < output.Length; n++)
        {
            double sum = bias[n];
            for (int k = 0; k < input.Length; k++)
            {
                sum += weight[(n * input.Length) + k] * input[k];
            }

            output[n] = sum;
        }

        return output;
    }
}
