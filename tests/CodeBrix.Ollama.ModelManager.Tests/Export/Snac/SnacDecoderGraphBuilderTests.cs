using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.Linq;
using CodeBrix.Ollama.Core;
using SilverAssertions;
using Xunit;

namespace CodeBrix.Ollama.ModelManager.Tests;

/// <summary>
/// Holds the SNAC decoder graph to its contract without running it: the inputs and the output by name, type and
/// dimension, the one operator set it imports, exactly which operators it uses and how often, every attribute of
/// every convolution, the repeat and the codebook lookups, the noise wiring, that every initializer is read and
/// every value is defined before it is read, and that the same state always writes the same bytes.
/// </summary>
public sealed class SnacDecoderGraphBuilderTests
{
    private static readonly Lazy<SnacDecoderLayout> Layout24kHz = new Lazy<SnacDecoderLayout>(SnacTestModel.Snac24kHz);

    private static readonly Lazy<Dictionary<string, SnacTensor>> State24kHz =
        new Lazy<Dictionary<string, SnacTensor>>(() => SnacTestModel.PlainState(Layout24kHz.Value));

    private static readonly Lazy<OnnxModelProto> Model24kHz = new Lazy<OnnxModelProto>(
        () => SnacDecoderGraphBuilder.Build(Layout24kHz.Value, State24kHz.Value, "1.2.3.4"));

    [Fact]
    public void Build_declares_the_contracts_inputs_and_output()
    {
        //Act
        OnnxGraphProto graph = Model24kHz.Value.Graph;

        //Assert
        graph.Inputs.Select(Describe).Should().Equal(
            "codes_0 int64 [1, T0]",
            "codes_1 int64 [1, 2*T0]",
            "codes_2 int64 [1, 4*T0]",
            "noise_0 float [1, 1, 32*T0]",
            "noise_1 float [1, 1, 256*T0]",
            "noise_2 float [1, 1, 1024*T0]",
            "noise_3 float [1, 1, 2048*T0]");
        graph.Outputs.Select(Describe).Should().Equal("audio float [1, 1, 2048*T0]");
        graph.Name.Should().Be("snac_decoder");
    }

    [Fact]
    public void Build_imports_opset_17_of_the_standard_domain_and_nothing_else()
    {
        //Act
        OnnxModelProto model = Model24kHz.Value;

        //Assert
        model.OpsetImports.Should().HaveCount(1);
        model.OpsetImports[0].Domain.Should().Be(string.Empty);
        model.OpsetImports[0].Version.Should().Be(17);
        model.IrVersion.Should().Be(8);
        model.ProducerName.Should().Be("CodeBrix.Ollama.ModelManager");
        model.ProducerVersion.Should().Be("1.2.3.4");
        model.Graph.Nodes.Should().OnlyContain(node => string.IsNullOrEmpty(node.Domain));
    }

    [Fact]
    public void Build_uses_exactly_the_operators_the_contract_names()
    {
        //Act
        Dictionary<string, int> histogram = Model24kHz.Value.Graph.Nodes
            .GroupBy(node => node.OpType)
            .ToDictionary(group => group.Key, group => group.Count(), StringComparer.Ordinal);

        //Assert - three lookups, two repeats, 34 convolutions and four transposed ones; five nodes per Snake
        //activation (29 of them: three Mul, one Sin, one Add), a Mul and an Add per noise block, an Add per
        //residual unit (12), two to sum the quantizers, and the Tanh.
        histogram.Should().BeEquivalentTo(new Dictionary<string, int>(StringComparer.Ordinal)
        {
            ["Gather"] = 3,
            ["Transpose"] = 3,
            ["Unsqueeze"] = 2,
            ["Expand"] = 2,
            ["Reshape"] = 2,
            ["Conv"] = 34,
            ["ConvTranspose"] = 4,
            ["Mul"] = (29 * 3) + 4,
            ["Sin"] = 29,
            ["Add"] = 29 + 4 + 12 + 2,
            ["Tanh"] = 1
        });
    }

    [Fact]
    public void Build_states_every_attribute_of_every_convolution()
    {
        //Arrange
        SnacDecoderLayout layout = Layout24kHz.Value;
        OnnxGraphProto graph = Model24kHz.Value.Graph;
        var checkedNodes = 0;

        //Act and Assert
        foreach (SnacConvLayout conv in layout.DecodeConvs)
        {
            OnnxNodeProto node = graph.Nodes.Single(candidate => candidate.Name == conv.Module + "." + conv.OpType);
            node.OpType.Should().Be(conv.IsTransposed ? "ConvTranspose" : "Conv");
            node.Attributes.Select(attribute => attribute.Name).Should().Equal(conv.IsTransposed
                ? new[] { "dilations", "group", "kernel_shape", "output_padding", "pads", "strides" }
                : new[] { "dilations", "group", "kernel_shape", "pads", "strides" });
            Ints(node, "dilations").Should().Equal((long)conv.Dilation);
            node.FindAttribute("group").Int.Should().Be(conv.Groups);
            Ints(node, "kernel_shape").Should().Equal((long)conv.Kernel);
            Ints(node, "pads").Should().Equal((long)conv.Padding, conv.Padding);
            Ints(node, "strides").Should().Equal((long)conv.Stride);
            if (conv.IsTransposed)
            {
                Ints(node, "output_padding").Should().Equal((long)conv.OutputPadding);
            }

            node.Inputs.Should().HaveCount(conv.HasBias ? 3 : 2);
            node.Inputs[1].Should().Be(conv.WeightName);
            graph.FindInitializer(conv.WeightName).Dimensions.Should().Equal(conv.WeightShape);
            checkedNodes++;
        }

        checkedNodes.Should().Be(38);
        graph.Nodes.SelectMany(node => node.Attributes).Should().NotContain(attribute => attribute.Name == "auto_pad");
    }

    [Fact]
    public void Build_reads_every_initializer_and_defines_every_value_before_it_is_read()
    {
        //Arrange
        OnnxGraphProto graph = Model24kHz.Value.Graph;
        var defined = new HashSet<string>(graph.Inputs.Select(input => input.Name), StringComparer.Ordinal);
        defined.UnionWith(graph.Initializers.Select(initializer => initializer.Name));
        var read = new HashSet<string>(StringComparer.Ordinal);
        var undefined = new List<string>();

        //Act
        foreach (OnnxNodeProto node in graph.Nodes)
        {
            foreach (string input in node.Inputs)
            {
                read.Add(input);
                if (!defined.Contains(input))
                {
                    undefined.Add(node.Name + " reads " + input);
                }
            }

            foreach (string output in node.Outputs)
            {
                defined.Add(output).Should().BeTrue();
            }
        }

        //Assert
        undefined.Should().BeEmpty();
        graph.Initializers.Select(initializer => initializer.Name).Should().OnlyContain(name => read.Contains(name));
        graph.Inputs.Select(input => input.Name).Should().OnlyContain(name => read.Contains(name));
        graph.Nodes.Select(node => node.Name).Should().OnlyHaveUniqueItems();
        graph.Initializers.Select(initializer => initializer.Name).Should().OnlyHaveUniqueItems();
        graph.Nodes[^1].OpType.Should().Be("Tanh");
        graph.Nodes[^1].Outputs.Should().Equal("audio");
        graph.Nodes.Count(node => node.Outputs.Contains("audio")).Should().Be(1);
    }

    [Fact]
    public void Build_stores_every_weight_of_the_state_as_it_is()
    {
        //Arrange
        SnacTensor upsample = State24kHz.Value["decoder.model.3.block.1.weight"];

        //Act
        OnnxTensorProto initializer = Model24kHz.Value.Graph.FindInitializer("decoder.model.3.block.1.weight");

        //Assert
        initializer.DataType.Should().Be((int)OnnxTensorDataType.Float);
        initializer.Dimensions.Should().Equal(512L, 256L, 16L);
        Floats(initializer).Should().Equal(upsample.Values);
        Model24kHz.Value.Graph.Initializers.Should().OnlyContain(tensor => tensor.RawData != null
            && !tensor.HasExternalData);
    }

    [Fact]
    public void Build_looks_codes_up_and_repeats_them_to_the_latent_length()
    {
        //Arrange
        OnnxGraphProto graph = Model24kHz.Value.Graph;

        //Act
        OnnxNodeProto gather = graph.Nodes.Single(node => node.Name == "quantizer.quantizers.1.codebook.Gather");
        OnnxNodeProto transpose = graph.Nodes.Single(node => node.Name == "quantizer.quantizers.1.Transpose");
        OnnxNodeProto unsqueeze = graph.Nodes.Single(
            node => node.Name == "quantizer.quantizers.1.repeat_interleave.Unsqueeze");
        OnnxNodeProto expand = graph.Nodes.Single(node => node.Name == "quantizer.quantizers.1.repeat_interleave.Expand");
        OnnxNodeProto reshape = graph.Nodes.Single(
            node => node.Name == "quantizer.quantizers.1.repeat_interleave.Reshape");

        //Assert
        gather.Inputs.Should().Equal("quantizer.quantizers.1.codebook.weight", "codes_1");
        gather.FindAttribute("axis").Int.Should().Be(0);
        transpose.Inputs.Should().Equal(gather.Outputs[0]);
        Ints(transpose, "perm").Should().Equal(0L, 2L, 1L);
        unsqueeze.Inputs.Should().Equal("quantizer.quantizers.1.out_proj.Conv_output", "snac.repeat.unsqueeze_axes");
        expand.Inputs.Should().Equal(unsqueeze.Outputs[0], "snac.repeat.expand_shape_2");
        reshape.Inputs.Should().Equal(expand.Outputs[0], "snac.repeat.flatten_shape");
        Int64s(graph.FindInitializer("snac.repeat.unsqueeze_axes")).Should().Equal(3L);
        Int64s(graph.FindInitializer("snac.repeat.expand_shape_4")).Should().Equal(1L, 1L, 1L, 4L);
        Int64s(graph.FindInitializer("snac.repeat.expand_shape_2")).Should().Equal(1L, 1L, 1L, 2L);
        Int64s(graph.FindInitializer("snac.repeat.flatten_shape")).Should().Equal(0L, 0L, -1L);
        graph.Nodes.Should().NotContain(node => node.Name.StartsWith("quantizer.quantizers.2.repeat_interleave",
            StringComparison.Ordinal));
        graph.Nodes.Single(node => node.Name == "quantizer.quantizers.2.z_q.Add").Inputs.Should().Equal(
            "quantizer.quantizers.1.z_q.Add_output", "quantizer.quantizers.2.out_proj.Conv_output");
        graph.Nodes.Single(node => node.Name == "decoder.model.0.Conv").Inputs[0]
            .Should().Be("quantizer.quantizers.2.z_q.Add_output");
    }

    [Fact]
    public void Build_feeds_each_noise_input_to_its_block()
    {
        //Arrange
        OnnxGraphProto graph = Model24kHz.Value.Graph;

        //Act and Assert
        for (int block = 0; block < 4; block++)
        {
            string module = "decoder.model." + (block + 2) + ".block.2";
            OnnxNodeProto projection = graph.Nodes.Single(node => node.Name == module + ".linear.Conv");
            projection.Inputs[0].Should().Be("decoder.model." + (block + 2) + ".block.1.ConvTranspose_output");
            OnnxNodeProto scale = graph.Nodes.Single(node => node.Name == module + ".noise.Mul");
            scale.Inputs.Should().Equal("noise_" + block, projection.Outputs[0]);
            OnnxNodeProto add = graph.Nodes.Single(node => node.Name == module + ".Add");
            add.Inputs.Should().Equal(projection.Inputs[0], scale.Outputs[0]);
        }
    }

    [Fact]
    public void Build_writes_snake_as_x_plus_its_reciprocal_times_the_square_of_the_sine()
    {
        //Arrange
        OnnxGraphProto graph = Model24kHz.Value.Graph;
        const string module = "decoder.model.6";

        //Act
        OnnxNodeProto scaled = graph.Nodes.Single(node => node.Name == module + ".alpha_x.Mul");
        OnnxNodeProto sine = graph.Nodes.Single(node => node.Name == module + ".Sin");
        OnnxNodeProto square = graph.Nodes.Single(node => node.Name == module + ".square.Mul");
        OnnxNodeProto term = graph.Nodes.Single(node => node.Name == module + ".reciprocal.Mul");
        OnnxNodeProto add = graph.Nodes.Single(node => node.Name == module + ".Add");

        //Assert
        scaled.Inputs.Should().Equal(module + ".alpha", "decoder.model.5.block.5.Add_output");
        sine.Inputs.Should().Equal(scaled.Outputs[0]);
        square.Inputs.Should().Equal(sine.Outputs[0], sine.Outputs[0]);
        term.Inputs.Should().Equal(module + ".alpha_reciprocal", square.Outputs[0]);
        add.Inputs.Should().Equal("decoder.model.5.block.5.Add_output", term.Outputs[0]);
        float[] alpha = State24kHz.Value[module + ".alpha"].Values;
        Floats(graph.FindInitializer(module + ".alpha_reciprocal")).Should().Equal(SnacSnakeLayout.Reciprocal(alpha));
        graph.FindInitializer(module + ".alpha_reciprocal").Dimensions.Should().Equal(1L, 64L, 1L);
    }

    [Fact]
    public void Build_adds_each_residual_units_shortcut_unchanged()
    {
        //Arrange
        OnnxGraphProto graph = Model24kHz.Value.Graph;

        //Act
        OnnxNodeProto add = graph.Nodes.Single(node => node.Name == "decoder.model.4.block.4.Add");

        //Assert
        add.Inputs.Should().Equal("decoder.model.4.block.3.Add_output", "decoder.model.4.block.4.block.3.Conv_output");
    }

    [Fact]
    public void Build_writes_the_same_bytes_for_the_same_state()
    {
        //Arrange
        SnacDecoderLayout layout = SnacTestModel.Tiny();

        //Act
        byte[] first = OnnxModel.FromProto(
            SnacDecoderGraphBuilder.Build(layout, SnacTestModel.PlainState(layout), "1.0"), null).Serialize();
        byte[] second = OnnxModel.FromProto(
            SnacDecoderGraphBuilder.Build(layout, SnacTestModel.PlainState(layout), "1.0"), null).Serialize();

        //Assert
        second.Should().Equal(first);
        OnnxModel reread = OnnxModel.Parse(first, null);
        reread.Graph.Nodes.Should().HaveCount(
            SnacDecoderGraphBuilder.Build(layout, SnacTestModel.PlainState(layout), "1.0").Graph.Nodes.Count);
        reread.Graph.Inputs.Select(input => input.Name).Should().Equal("codes_0", "codes_1", "noise_0", "noise_1");
    }

    [Fact]
    public void Build_refuses_a_state_that_lacks_a_tensor()
    {
        //Arrange
        SnacDecoderLayout layout = SnacTestModel.Tiny();
        Dictionary<string, SnacTensor> state = SnacTestModel.PlainState(layout);
        state.Remove("decoder.model.2.block.2.linear.weight");

        //Act
        Action act = () => SnacDecoderGraphBuilder.Build(layout, state, null);

        //Assert
        act.Should().Throw<ArgumentException>().Which.Message.Should().Contain("decoder.model.2.block.2.linear.weight");
    }

    [Fact]
    public void Build_refuses_a_tensor_of_another_shape()
    {
        //Arrange
        SnacDecoderLayout layout = SnacTestModel.Tiny();
        Dictionary<string, SnacTensor> state = SnacTestModel.PlainState(layout);
        state["decoder.model.1.bias"] = new SnacTensor("decoder.model.1.bias", new long[] { 1, 8 }, new float[8]);

        //Act
        Action act = () => SnacDecoderGraphBuilder.Build(layout, state, null);

        //Assert
        act.Should().Throw<ArgumentException>().Which.Message.Should().Contain("[1, 8]");
    }

    [Fact]
    public void Build_refuses_a_tensor_the_decoder_does_not_use()
    {
        //Arrange
        SnacDecoderLayout layout = SnacTestModel.Tiny();
        Dictionary<string, SnacTensor> state = SnacTestModel.PlainState(layout);
        state["encoder.block.0.weight"] = new SnacTensor("encoder.block.0.weight", new long[] { 2, 1, 7 }, new float[14]);

        //Act
        Action act = () => SnacDecoderGraphBuilder.Build(layout, state, null);

        //Assert
        act.Should().Throw<ArgumentException>().Which.Message.Should().Contain("encoder.block.0.weight");
    }

    private static string Describe(OnnxValueInfoProto value)
    {
        OnnxTensorTypeProto type = value.Type.TensorType;
        string element = type.ElementType == (int)OnnxTensorDataType.Int64 ? "int64"
            : type.ElementType == (int)OnnxTensorDataType.Float ? "float"
            : "other";
        IEnumerable<string> dimensions = type.Shape.Dimensions.Select(
            dimension => dimension.DimensionParameter ?? dimension.DimensionValue.ToString());
        return value.Name + " " + element + " [" + string.Join(", ", dimensions) + "]";
    }

    private static IReadOnlyList<long> Ints(OnnxNodeProto node, string name)
    {
        OnnxAttributeProto attribute = node.FindAttribute(name);
        attribute.AttributeType.Should().Be((int)OnnxAttributeType.Ints);
        return attribute.Ints;
    }

    private static float[] Floats(OnnxTensorProto tensor)
    {
        var values = new float[tensor.RawData.Length / sizeof(float)];
        for (int i = 0; i < values.Length; i++)
        {
            values[i] = BinaryPrimitives.ReadSingleLittleEndian(tensor.RawData.AsSpan(i * sizeof(float)));
        }

        return values;
    }

    private static long[] Int64s(OnnxTensorProto tensor)
    {
        tensor.DataType.Should().Be((int)OnnxTensorDataType.Int64);
        var values = new long[tensor.RawData.Length / sizeof(long)];
        for (int i = 0; i < values.Length; i++)
        {
            values[i] = BinaryPrimitives.ReadInt64LittleEndian(tensor.RawData.AsSpan(i * sizeof(long)));
        }

        return values;
    }
}
