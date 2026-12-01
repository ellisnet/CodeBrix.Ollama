using System;
using System.Collections.Generic;
using System.Threading.Tasks;
using CodeBrix.Ollama.ModelRunner;
using SilverAssertions;
using Xunit;

namespace CodeBrix.Ollama.ModelRunner.Tests;

/// <summary>
/// <c>Conv</c> through a whole graph: values worked out by hand for every attribute, the exact layer shapes of
/// a SNAC audio decoder against the reference, the run-time failures, and every graph the engine must refuse
/// when it is loaded.
/// </summary>
/// <remarks>
/// The graphs are written in code by <see cref="OnnxGraphWriter"/>, because the operator oracles' generator
/// needs a Python this suite does not have; the values below were worked out by hand from the specification's
/// definition, and the larger shapes are held to <see cref="OnnxConvolutionReference"/>.
/// </remarks>
public sealed class OnnxConvKernelTests
{
    /// <summary>Padding at both ends reads as nought, on the depthwise path and the multiply path alike.</summary>
    /// <param name="path">The arithmetic path.</param>
    [Theory]
    [InlineData(OnnxKernelPath.Scalar)]
    [InlineData(OnnxKernelPath.Vector)]
    [InlineData(OnnxKernelPath.Automatic)]
    public async Task Run_pads_both_ends(OnnxKernelPath path)
    {
        //Arrange
        var depthwise = Graph(new[] { 1f, 1f, 1f }, new long[] { 1, 1, 3 }, null, OnnxTestAttribute.Ints("pads", 1, 1));
        var multiply = Graph(
            new[] { 1f, 1f, 1f, 0f, 0f, 1f }, new long[] { 1, 2, 3 }, null, OnnxTestAttribute.Ints("pads", 1, 1));

        //Act
        var one = await RunAsync(depthwise, new[] { 1f, 2f, 3f, 4f }, new long[] { 1, 1, 4 }, path);
        var two = await RunAsync(multiply, new[] { 1f, 2f, 3f, 4f, 1f, 1f, 1f, 1f }, new long[] { 1, 2, 4 }, path);

        //Assert
        one.Shape.Should().Equal(1L, 1L, 4L);
        one.Floats.Should().Equal(3f, 6f, 9f, 7f);
        two.Floats.Should().Equal(4f, 7f, 10f, 7f);
    }

    /// <summary>A stride moves the kernel that many positions along the input for each output position.</summary>
    /// <param name="path">The arithmetic path.</param>
    [Theory]
    [InlineData(OnnxKernelPath.Scalar)]
    [InlineData(OnnxKernelPath.Vector)]
    public async Task Run_strides(OnnxKernelPath path)
    {
        //Arrange
        var graph = Graph(new[] { 1f, 2f }, new long[] { 1, 1, 2 }, null, OnnxTestAttribute.Ints("strides", 2));

        //Act
        var y = await RunAsync(graph, new[] { 1f, 2f, 3f, 4f, 5f, 6f, 7f }, new long[] { 1, 1, 7 }, path);

        //Assert
        y.Shape.Should().Equal(1L, 1L, 3L);
        y.Floats.Should().Equal(5f, 11f, 17f);
    }

    /// <summary>A dilation spaces the taps apart, and the bias is added once to each output.</summary>
    /// <param name="path">The arithmetic path.</param>
    [Theory]
    [InlineData(OnnxKernelPath.Scalar)]
    [InlineData(OnnxKernelPath.Vector)]
    public async Task Run_dilates(OnnxKernelPath path)
    {
        //Arrange
        var graph = Graph(
            new[] { 1f, -1f, 0.5f, 0f }, new long[] { 1, 2, 2 }, new[] { 1f }, OnnxTestAttribute.Ints("dilations", 3));
        var x = new[] { 1f, 2f, 3f, 4f, 5f, 6f, 10f, 20f, 30f, 40f, 50f, 60f };

        //Act
        var y = await RunAsync(graph, x, new long[] { 1, 2, 6 }, path);

        //Assert
        y.Floats.Should().Equal(3f, 8f, 13f);
    }

    /// <summary>Each group of output channels reads only its own group of input channels.</summary>
    /// <param name="path">The arithmetic path.</param>
    [Theory]
    [InlineData(OnnxKernelPath.Scalar)]
    [InlineData(OnnxKernelPath.Vector)]
    public async Task Run_groups(OnnxKernelPath path)
    {
        //Arrange
        var graph = Graph(new[] { 1f, 2f, 3f, 4f }, new long[] { 2, 2, 1 }, null, OnnxTestAttribute.Int("group", 2));

        //Act
        var y = await RunAsync(graph, new[] { 1f, 1f, 2f, 2f, 3f, 3f, 4f, 4f }, new long[] { 1, 4, 2 }, path);

        //Assert
        y.Shape.Should().Equal(1L, 2L, 2L);
        y.Floats.Should().Equal(5f, 5f, 25f, 25f);
    }

    /// <summary>A depthwise layer with two output channels per input channel, padded at the start only.</summary>
    /// <param name="path">The arithmetic path.</param>
    [Theory]
    [InlineData(OnnxKernelPath.Scalar)]
    [InlineData(OnnxKernelPath.Vector)]
    public async Task Run_depthwise_with_a_channel_multiplier(OnnxKernelPath path)
    {
        //Arrange
        var graph = Graph(
            new[] { 1f, 1f, 1f, -1f, 2f, 0f, 0f, 1f }, new long[] { 4, 1, 2 }, new[] { 0f, 1f, 2f, 3f },
            OnnxTestAttribute.Int("group", 2), OnnxTestAttribute.Ints("pads", 1, 0));

        //Act
        var y = await RunAsync(graph, new[] { 1f, 2f, 3f, 10f, 20f, 30f }, new long[] { 1, 2, 3 }, path);

        //Assert
        y.Shape.Should().Equal(1L, 4L, 3L);
        y.Floats.Should().Equal(1f, 3f, 5f, 0f, 0f, 0f, 2f, 22f, 42f, 13f, 23f, 33f);
    }

    /// <summary>A bias named as an empty input is a missing bias.</summary>
    [Fact]
    public async Task Run_treats_an_empty_bias_name_as_no_bias()
    {
        //Arrange
        var graph = new OnnxGraphWriter()
            .Input("x", 1, 2, -1).Output("y").Weight("w", new[] { 1f, 1f, 1f, 1f }, 1, 2, 2)
            .Node("Conv", "conv", new[] { "x", "w", string.Empty }, new[] { "y" });

        //Act
        var y = await RunAsync(graph, new[] { 1f, 2f, 3f, 10f, 20f, 30f }, new long[] { 1, 2, 3 }, OnnxKernelPath.Automatic);

        //Assert
        y.Floats.Should().Equal(33f, 55f);
    }

    /// <summary>auto_pad VALID is no padding at all.</summary>
    [Fact]
    public async Task Run_with_auto_pad_valid_pads_nothing()
    {
        //Arrange
        var graph = Graph(new[] { 1f, 1f, 1f }, new long[] { 1, 1, 3 }, null, OnnxTestAttribute.Text("auto_pad", "VALID"));

        //Act
        var y = await RunAsync(graph, new[] { 1f, 2f, 3f, 4f, 5f }, new long[] { 1, 1, 5 }, OnnxKernelPath.Automatic);

        //Assert
        y.Floats.Should().Equal(6f, 9f, 12f);
    }

    /// <summary>A weight the graph computes is laid out afresh on every run, and a second run sees the new one.</summary>
    [Fact]
    public async Task Run_with_a_computed_weight_uses_the_weight_of_each_run()
    {
        //Arrange
        var graph = new OnnxGraphWriter()
            .Input("x", 1, 1, -1).Input("w", 1, 1, 3).Output("y")
            .Node("Conv", "conv", new[] { "x", "w" }, new[] { "y" },
                OnnxTestAttribute.Ints("kernel_shape", 3), OnnxTestAttribute.Ints("pads", 1, 1));
        await using var model = await OnnxTestGraphs.LoadAsync(graph);
        var x = OnnxTensor.FromFloats(new[] { 1f, 2f, 3f, 4f }, 1, 1, 4);

        //Act
        var first = model.Run(new Dictionary<string, OnnxTensor>
        {
            ["x"] = x, ["w"] = OnnxTensor.FromFloats(new[] { 1f, 1f, 1f }, 1, 1, 3),
        })["y"];
        var second = model.Run(new Dictionary<string, OnnxTensor>
        {
            ["x"] = x, ["w"] = OnnxTensor.FromFloats(new[] { 0f, 1f, 0f }, 1, 1, 3),
        })["y"];

        //Assert
        first.Floats.Should().Equal(3f, 6f, 9f, 7f);
        second.Floats.Should().Equal(1f, 2f, 3f, 4f);
    }

    /// <summary>
    /// Every convolution a SNAC 24 kHz decoder is made of, at its own channel counts and with buffer reuse
    /// both on and off, agrees with the reference: the depthwise residual layers at dilations one, three and
    /// nine, the pointwise layers with and without a bias, the input projection and the output layer.
    /// </summary>
    /// <param name="layer">The layer.</param>
    /// <param name="reuse">Whether the arena reuses buffers.</param>
    [Theory]
    [InlineData("residual_depthwise_d1", true)]
    [InlineData("residual_depthwise_d3", true)]
    [InlineData("residual_depthwise_d9", false)]
    [InlineData("residual_pointwise", true)]
    [InlineData("noise_pointwise_without_bias", false)]
    [InlineData("input_depthwise", true)]
    [InlineData("input_pointwise", true)]
    [InlineData("output", true)]
    public async Task Run_matches_the_reference_on_snac_decoder_layers(string layer, bool reuse)
    {
        //Arrange
        (int channels, int outputs, int kernel, int dilation, int pad, int group, int length, bool withBias) = layer switch
        {
            "residual_depthwise_d1" => (64, 64, 7, 1, 3, 64, 2000, true),
            "residual_depthwise_d3" => (128, 128, 7, 3, 9, 128, 900, true),
            "residual_depthwise_d9" => (256, 256, 7, 9, 27, 256, 300, true),
            "residual_pointwise" => (256, 256, 1, 1, 0, 1, 300, true),
            "noise_pointwise_without_bias" => (128, 128, 1, 1, 0, 1, 500, false),
            "input_depthwise" => (768, 768, 7, 1, 3, 768, 20, true),
            "input_pointwise" => (768, 1024, 1, 1, 0, 1, 20, true),
            _ => (64, 1, 7, 1, 3, 1, 2000, true),
        };
        var random = new Random(layer.Length * 31);
        int inputPerGroup = channels / group;
        float[] w = Values(random, outputs * inputPerGroup * kernel);
        float[] bias = withBias ? Values(random, outputs) : null;
        float[] x = Values(random, channels * length);
        var graph = Graph(
            w, new long[] { outputs, inputPerGroup, kernel }, bias,
            OnnxTestAttribute.Ints("kernel_shape", kernel), OnnxTestAttribute.Ints("dilations", dilation),
            OnnxTestAttribute.Ints("pads", pad, pad), OnnxTestAttribute.Ints("strides", 1),
            OnnxTestAttribute.Int("group", group));
        float[] expected = OnnxConvolutionReference.Conv(
            x, 1, channels, length, w, outputs, kernel, bias, 1, dilation, pad, pad, group, out int outputLength);

        //Act
        var y = await OnnxTestGraphs.RunAsync(
            graph, new Dictionary<string, OnnxTensor> { ["x"] = OnnxTensor.FromFloats(x, 1, channels, length) },
            new OnnxRunnerOptions { ReuseBuffers = reuse });

        //Assert
        y.Shape.Should().Equal(1L, outputs, outputLength);
        outputLength.Should().Be(length);
        OnnxConvolutionReference.RelativeDifference(expected, y.Floats).Should().BeLessThan(2e-5);
    }

    /// <summary>An input whose channels do not match the weight fails the run, naming both.</summary>
    [Fact]
    public async Task Run_with_the_wrong_number_of_channels_fails()
    {
        //Arrange
        await using var model = await OnnxTestGraphs.LoadAsync(Graph(new float[6], new long[] { 1, 2, 3 }, null));
        var inputs = new Dictionary<string, OnnxTensor> { ["x"] = OnnxTensor.FromFloats(new float[12], 1, 3, 4) };

        //Act
        Action act = () => model.Run(inputs);

        //Assert
        act.Should().Throw<InferenceException>().Which.Message.Should().Contain("3 channels");
    }

    /// <summary>A two-dimensional input to a one-dimensional node fails the run.</summary>
    [Fact]
    public async Task Run_with_an_input_of_rank_four_fails()
    {
        //Arrange
        await using var model = await OnnxTestGraphs.LoadAsync(Graph(new float[3], new long[] { 1, 1, 3 }, null));
        var inputs = new Dictionary<string, OnnxTensor> { ["x"] = OnnxTensor.FromFloats(new float[16], 1, 1, 4, 4) };

        //Act
        Action act = () => model.Run(inputs);

        //Assert
        act.Should().Throw<InferenceException>().Which.Message.Should().Contain("[N, C, L]");
    }

    /// <summary>An input too short to place the kernel on fails the run rather than giving an empty output.</summary>
    [Fact]
    public async Task Run_with_an_input_shorter_than_the_kernel_fails()
    {
        //Arrange
        await using var model = await OnnxTestGraphs.LoadAsync(Graph(new float[5], new long[] { 1, 1, 5 }, null));
        var inputs = new Dictionary<string, OnnxTensor> { ["x"] = OnnxTensor.FromFloats(new float[3], 1, 1, 3) };

        //Act
        Action act = () => model.Run(inputs);

        //Assert
        act.Should().Throw<InferenceException>().Which.Message.Should().Contain("too short");
    }

    /// <summary>
    /// Every graph this engine cannot run exactly is refused when it is loaded, the message naming the node and
    /// what was refused.
    /// </summary>
    /// <param name="name">The case.</param>
    /// <param name="expected">Text the refusal has to carry.</param>
    [Theory]
    [InlineData("two_dimensional", "2 spatial axes")]
    [InlineData("rank_two_weight", "two channel axes")]
    [InlineData("kernel_shape_for_two_axes", "kernel_shape says 2 spatial axes")]
    [InlineData("same_upper", "SAME_UPPER")]
    [InlineData("same_lower", "SAME_LOWER")]
    [InlineData("unknown_auto_pad", "SOMETIMES")]
    [InlineData("valid_with_pads", "VALID")]
    [InlineData("negative_pads", "pads")]
    [InlineData("three_pads", "pads list 3 values")]
    [InlineData("zero_stride", "strides")]
    [InlineData("zero_dilation", "dilations")]
    [InlineData("zero_group", "group")]
    [InlineData("group_does_not_divide", "does not divide")]
    [InlineData("kernel_shape_disagrees", "kernel_shape is [5]")]
    [InlineData("computed_weight_without_kernel_shape", "kernel_shape")]
    [InlineData("int64_weight", "int64")]
    [InlineData("bias_of_the_wrong_length", "bias")]
    [InlineData("unknown_attribute", "mystery")]
    [InlineData("output_padding", "output_padding")]
    public async Task LoadAsync_refuses_a_convolution_it_cannot_run(string name, string expected)
    {
        //Arrange
        OnnxGraphWriter graph = name switch
        {
            "two_dimensional" => Graph(new float[9], new long[] { 1, 1, 3, 3 }, null),
            "rank_two_weight" => Graph(new float[3], new long[] { 1, 3 }, null),
            "kernel_shape_for_two_axes" => Graph(new float[3], new long[] { 1, 1, 3 }, null, OnnxTestAttribute.Ints("kernel_shape", 3, 3)),
            "same_upper" => Graph(new float[3], new long[] { 1, 1, 3 }, null, OnnxTestAttribute.Text("auto_pad", "SAME_UPPER")),
            "same_lower" => Graph(new float[3], new long[] { 1, 1, 3 }, null, OnnxTestAttribute.Text("auto_pad", "SAME_LOWER")),
            "unknown_auto_pad" => Graph(new float[3], new long[] { 1, 1, 3 }, null, OnnxTestAttribute.Text("auto_pad", "SOMETIMES")),
            "valid_with_pads" => Graph(new float[3], new long[] { 1, 1, 3 }, null, OnnxTestAttribute.Text("auto_pad", "VALID"), OnnxTestAttribute.Ints("pads", 1, 1)),
            "negative_pads" => Graph(new float[3], new long[] { 1, 1, 3 }, null, OnnxTestAttribute.Ints("pads", -1, 0)),
            "three_pads" => Graph(new float[3], new long[] { 1, 1, 3 }, null, OnnxTestAttribute.Ints("pads", 1, 1, 1)),
            "zero_stride" => Graph(new float[3], new long[] { 1, 1, 3 }, null, OnnxTestAttribute.Ints("strides", 0)),
            "zero_dilation" => Graph(new float[3], new long[] { 1, 1, 3 }, null, OnnxTestAttribute.Ints("dilations", 0)),
            "zero_group" => Graph(new float[3], new long[] { 1, 1, 3 }, null, OnnxTestAttribute.Int("group", 0)),
            "group_does_not_divide" => Graph(new float[9], new long[] { 3, 1, 3 }, null, OnnxTestAttribute.Int("group", 2)),
            "kernel_shape_disagrees" => Graph(new float[3], new long[] { 1, 1, 3 }, null, OnnxTestAttribute.Ints("kernel_shape", 5)),
            "computed_weight_without_kernel_shape" => new OnnxGraphWriter()
                .Input("x", 1, 1, -1).Input("w", 1, 1, 3).Output("y")
                .Node("Conv", "conv", new[] { "x", "w" }, new[] { "y" }),
            "int64_weight" => new OnnxGraphWriter()
                .Input("x", 1, 1, -1).Output("y").Weight("w", new long[3], 1, 1, 3)
                .Node("Conv", "conv", new[] { "x", "w" }, new[] { "y" }),
            "bias_of_the_wrong_length" => Graph(new float[3], new long[] { 1, 1, 3 }, new float[2]),
            "unknown_attribute" => Graph(new float[3], new long[] { 1, 1, 3 }, null, OnnxTestAttribute.Int("mystery", 1)),
            _ => Graph(new float[3], new long[] { 1, 1, 3 }, null, OnnxTestAttribute.Ints("output_padding", 1)),
        };

        //Act
        Func<Task> act = async () => await OnnxTestGraphs.LoadAsync(graph);

        //Assert
        var message = (await act.Should().ThrowAsync<ModelLoadException>()).Which.Message;
        message.Should().Contain("Conv node 'conv'");
        message.Should().Contain(expected);
    }

    private static OnnxGraphWriter Graph(
        float[] weight, long[] shape, float[] bias, params OnnxTestAttribute[] attributes)
    {
        var graph = new OnnxGraphWriter().Input("x", -1, -1, -1).Output("y").Weight("w", weight, shape);
        if (bias != null) graph.Weight("b", bias, bias.Length);
        return graph.Node(
            "Conv", "conv", bias == null ? new[] { "x", "w" } : new[] { "x", "w", "b" }, new[] { "y" }, attributes);
    }

    private static Task<OnnxTensor> RunAsync(OnnxGraphWriter graph, float[] x, long[] shape, OnnxKernelPath path) =>
        OnnxTestGraphs.RunAsync(
            graph, new Dictionary<string, OnnxTensor> { ["x"] = OnnxTensor.FromFloats(x, shape) },
            new OnnxRunnerOptions { KernelPath = path });

    private static float[] Values(Random random, int count)
    {
        var values = new float[count];
        for (int i = 0; i < count; i++) values[i] = (float)((random.NextDouble() * 2) - 1);
        return values;
    }
}
