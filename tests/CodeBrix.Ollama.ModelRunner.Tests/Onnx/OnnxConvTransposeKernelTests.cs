using System;
using System.Collections.Generic;
using System.Threading.Tasks;
using CodeBrix.Ollama.ModelRunner;
using SilverAssertions;
using Xunit;

namespace CodeBrix.Ollama.ModelRunner.Tests;

/// <summary>
/// <c>ConvTranspose</c> through a whole graph: values worked out by hand for every attribute, the exact
/// upsampling layers of a SNAC audio decoder against the reference, a run-time failure, and every graph the
/// engine must refuse when it is loaded.
/// </summary>
/// <remarks>
/// The weight is [C, M/group, k] - INPUT channels first - and every hand-worked case below is written that
/// way. Each output is computed by spreading each input position over the kernel, at the stride, and cropping
/// the padding off both ends.
/// </remarks>
public sealed class OnnxConvTransposeKernelTests
{
    /// <summary>Each input position is spread over the kernel and the overlaps add up.</summary>
    /// <param name="path">The arithmetic path.</param>
    [Theory]
    [InlineData(OnnxKernelPath.Scalar)]
    [InlineData(OnnxKernelPath.Vector)]
    [InlineData(OnnxKernelPath.Automatic)]
    public async Task Run_spreads_each_input_over_the_kernel(OnnxKernelPath path)
    {
        //Arrange
        var graph = Graph(new[] { 1f, 1f, 1f }, new long[] { 1, 1, 3 }, null);

        //Act
        var y = await RunAsync(graph, new[] { 1f, 2f }, new long[] { 1, 1, 2 }, path);

        //Assert
        y.Shape.Should().Equal(1L, 1L, 4L);
        y.Floats.Should().Equal(1f, 3f, 3f, 2f);
    }

    /// <summary>A stride spaces the input positions apart, and the padding is cropped off both ends.</summary>
    /// <param name="path">The arithmetic path.</param>
    [Theory]
    [InlineData(OnnxKernelPath.Scalar)]
    [InlineData(OnnxKernelPath.Vector)]
    public async Task Run_strides_and_crops_the_padding(OnnxKernelPath path)
    {
        //Arrange
        var unpadded = Graph(new[] { 1f, 2f, 3f }, new long[] { 1, 1, 3 }, null, OnnxTestAttribute.Ints("strides", 2));
        var padded = Graph(
            new[] { 1f, 2f, 3f }, new long[] { 1, 1, 3 }, null,
            OnnxTestAttribute.Ints("strides", 2), OnnxTestAttribute.Ints("pads", 1, 1));

        //Act
        var full = await RunAsync(unpadded, new[] { 1f, 2f, 3f }, new long[] { 1, 1, 3 }, path);
        var cropped = await RunAsync(padded, new[] { 1f, 2f, 3f }, new long[] { 1, 1, 3 }, path);

        //Assert
        full.Floats.Should().Equal(1f, 2f, 5f, 4f, 9f, 6f, 9f);
        cropped.Floats.Should().Equal(2f, 5f, 4f, 9f, 6f);
    }

    /// <summary>
    /// output_padding lengthens the output at its end only; a position it adds that no tap reaches holds the
    /// bias alone.
    /// </summary>
    /// <param name="path">The arithmetic path.</param>
    [Theory]
    [InlineData(OnnxKernelPath.Scalar)]
    [InlineData(OnnxKernelPath.Vector)]
    public async Task Run_adds_output_padding_at_the_end(OnnxKernelPath path)
    {
        //Arrange
        var withBias = Graph(
            new[] { 1f, 2f, 3f }, new long[] { 1, 1, 3 }, new[] { 0.5f },
            OnnxTestAttribute.Ints("strides", 2), OnnxTestAttribute.Ints("output_padding", 1));
        var padded = Graph(
            new[] { 1f, 2f, 3f }, new long[] { 1, 1, 3 }, null,
            OnnxTestAttribute.Ints("strides", 2), OnnxTestAttribute.Ints("output_padding", 1),
            OnnxTestAttribute.Ints("pads", 1, 1));

        //Act
        var lengthened = await RunAsync(withBias, new[] { 1f, 2f, 3f }, new long[] { 1, 1, 3 }, path);
        var cropped = await RunAsync(padded, new[] { 1f, 2f, 3f }, new long[] { 1, 1, 3 }, path);

        //Assert
        lengthened.Floats.Should().Equal(1.5f, 2.5f, 5.5f, 4.5f, 9.5f, 6.5f, 9.5f, 0.5f);
        cropped.Floats.Should().Equal(2f, 5f, 4f, 9f, 6f, 9f);
    }

    /// <summary>A depthwise layer of ones whose stride is its kernel repeats each element that many times.</summary>
    /// <param name="path">The arithmetic path.</param>
    [Theory]
    [InlineData(OnnxKernelPath.Scalar)]
    [InlineData(OnnxKernelPath.Vector)]
    public async Task Run_repeats_each_element_when_the_stride_is_the_kernel(OnnxKernelPath path)
    {
        //Arrange
        var graph = Graph(
            new[] { 1f, 1f, 1f, 1f, 1f, 1f }, new long[] { 2, 1, 3 }, null,
            OnnxTestAttribute.Ints("strides", 3), OnnxTestAttribute.Int("group", 2));

        //Act
        var y = await RunAsync(graph, new[] { 1f, 2f, 5f, 6f }, new long[] { 1, 2, 2 }, path);

        //Assert
        y.Shape.Should().Equal(1L, 2L, 6L);
        y.Floats.Should().Equal(1f, 1f, 1f, 2f, 2f, 2f, 5f, 5f, 5f, 6f, 6f, 6f);
    }

    /// <summary>A dilation spaces the taps apart, also when it is longer than the stride.</summary>
    /// <param name="path">The arithmetic path.</param>
    [Theory]
    [InlineData(OnnxKernelPath.Scalar)]
    [InlineData(OnnxKernelPath.Vector)]
    public async Task Run_dilates(OnnxKernelPath path)
    {
        //Arrange
        var graph = Graph(
            new[] { 1f, 10f }, new long[] { 1, 1, 2 }, null,
            OnnxTestAttribute.Ints("strides", 2), OnnxTestAttribute.Ints("dilations", 3));

        //Act
        var y = await RunAsync(graph, new[] { 1f, 2f, 3f }, new long[] { 1, 1, 3 }, path);

        //Assert
        y.Floats.Should().Equal(1f, 0f, 2f, 10f, 3f, 20f, 0f, 30f);
    }

    /// <summary>Each group of input channels writes only its own group of output channels.</summary>
    /// <param name="path">The arithmetic path.</param>
    [Theory]
    [InlineData(OnnxKernelPath.Scalar)]
    [InlineData(OnnxKernelPath.Vector)]
    public async Task Run_groups(OnnxKernelPath path)
    {
        //Arrange
        var graph = Graph(
            new[] { 1f, 2f, 3f, 4f, 5f, 6f, 7f, 8f }, new long[] { 4, 2, 1 }, null, OnnxTestAttribute.Int("group", 2));

        //Act
        var y = await RunAsync(graph, new[] { 1f, 10f, 100f, 1000f }, new long[] { 1, 4, 1 }, path);

        //Assert
        y.Shape.Should().Equal(1L, 4L, 1L);
        y.Floats.Should().Equal(31f, 42f, 7500f, 8600f);
    }

    /// <summary>A stride longer than the kernel leaves positions no tap reaches, and they hold the bias alone.</summary>
    [Fact]
    public async Task Run_leaves_the_bias_where_no_tap_reaches()
    {
        //Arrange
        var graph = Graph(new[] { 1f, 1f }, new long[] { 1, 1, 2 }, new[] { 0.25f }, OnnxTestAttribute.Ints("strides", 4));

        //Act
        var y = await RunAsync(graph, new[] { 1f, 2f }, new long[] { 1, 1, 2 }, OnnxKernelPath.Automatic);

        //Assert
        y.Floats.Should().Equal(1.25f, 1.25f, 0.25f, 0.25f, 2.25f, 2.25f);
    }

    /// <summary>
    /// The four upsampling layers of a SNAC 24 kHz decoder, at their own channel counts, kernels, strides and
    /// padding, and the depthwise repeat-by-four an exporter may use for the coarser codes, agree with the
    /// reference.
    /// </summary>
    /// <param name="layer">The layer.</param>
    [Theory]
    [InlineData("upsample_1024_to_512")]
    [InlineData("upsample_512_to_256")]
    [InlineData("upsample_256_to_128")]
    [InlineData("upsample_128_to_64")]
    [InlineData("repeat_by_four")]
    public async Task Run_matches_the_reference_on_snac_decoder_layers(string layer)
    {
        //Arrange
        (int channels, int perGroup, int kernel, int stride, int pad, int group, int length, bool ones) = layer switch
        {
            "upsample_1024_to_512" => (1024, 512, 16, 8, 4, 1, 5, false),
            "upsample_512_to_256" => (512, 256, 16, 8, 4, 1, 12, false),
            "upsample_256_to_128" => (256, 128, 8, 4, 2, 1, 40, false),
            "upsample_128_to_64" => (128, 64, 4, 2, 1, 1, 90, false),
            _ => (16, 1, 4, 4, 0, 16, 50, true),
        };
        var random = new Random(layer.Length * 17);
        float[] w = ones ? Ones(channels * perGroup * kernel) : Values(random, channels * perGroup * kernel);
        float[] bias = ones ? null : Values(random, perGroup * group);
        float[] x = Values(random, channels * length);
        var graph = Graph(
            w, new long[] { channels, perGroup, kernel }, bias,
            OnnxTestAttribute.Ints("kernel_shape", kernel), OnnxTestAttribute.Ints("strides", stride),
            OnnxTestAttribute.Ints("pads", pad, pad), OnnxTestAttribute.Ints("output_padding", 0),
            OnnxTestAttribute.Ints("dilations", 1), OnnxTestAttribute.Int("group", group));
        float[] expected = OnnxConvolutionReference.ConvTranspose(
            x, 1, channels, length, w, perGroup, kernel, bias, stride, 1, pad, pad, 0, group, out int outputLength);

        //Act
        var y = await OnnxTestGraphs.RunAsync(
            graph, new Dictionary<string, OnnxTensor> { ["x"] = OnnxTensor.FromFloats(x, 1, channels, length) });

        //Assert
        y.Shape.Should().Equal(1L, perGroup * group, outputLength);
        outputLength.Should().Be(length * stride);
        OnnxConvolutionReference.RelativeDifference(expected, y.Floats).Should().BeLessThan(2e-5);
    }

    /// <summary>An input whose channels do not match the weight fails the run.</summary>
    [Fact]
    public async Task Run_with_the_wrong_number_of_channels_fails()
    {
        //Arrange
        await using var model = await OnnxTestGraphs.LoadAsync(Graph(new float[6], new long[] { 2, 1, 3 }, null));
        var inputs = new Dictionary<string, OnnxTensor> { ["x"] = OnnxTensor.FromFloats(new float[4], 1, 1, 4) };

        //Act
        Action act = () => model.Run(inputs);

        //Assert
        act.Should().Throw<InferenceException>().Which.Message.Should().Contain("1 channels");
    }

    /// <summary>Every transposed convolution this engine cannot run exactly is refused when it is loaded.</summary>
    /// <param name="name">The case.</param>
    /// <param name="expected">Text the refusal has to carry.</param>
    [Theory]
    [InlineData("output_shape", "output_shape")]
    [InlineData("output_padding_too_large", "less than one or the other")]
    [InlineData("negative_output_padding", "output_padding")]
    [InlineData("same_upper", "SAME_UPPER")]
    [InlineData("two_dimensional", "2 spatial axes")]
    [InlineData("group_does_not_divide", "does not divide")]
    [InlineData("bias_of_the_wrong_length", "bias")]
    public async Task LoadAsync_refuses_a_transposed_convolution_it_cannot_run(string name, string expected)
    {
        //Arrange
        OnnxGraphWriter graph = name switch
        {
            "output_shape" => Graph(new float[3], new long[] { 1, 1, 3 }, null, OnnxTestAttribute.Ints("output_shape", 10)),
            "output_padding_too_large" => Graph(
                new float[3], new long[] { 1, 1, 3 }, null,
                OnnxTestAttribute.Ints("strides", 2), OnnxTestAttribute.Ints("output_padding", 2)),
            "negative_output_padding" => Graph(new float[3], new long[] { 1, 1, 3 }, null, OnnxTestAttribute.Ints("output_padding", -1)),
            "same_upper" => Graph(new float[3], new long[] { 1, 1, 3 }, null, OnnxTestAttribute.Text("auto_pad", "SAME_UPPER")),
            "two_dimensional" => Graph(new float[4], new long[] { 1, 1, 2, 2 }, null),
            "group_does_not_divide" => Graph(new float[6], new long[] { 3, 1, 2 }, null, OnnxTestAttribute.Int("group", 2)),
            _ => Graph(new float[6], new long[] { 1, 2, 3 }, new float[1]),
        };

        //Act
        Func<Task> act = async () => await OnnxTestGraphs.LoadAsync(graph);

        //Assert
        var message = (await act.Should().ThrowAsync<ModelLoadException>()).Which.Message;
        message.Should().Contain("ConvTranspose node 'convt'");
        message.Should().Contain(expected);
    }

    private static OnnxGraphWriter Graph(
        float[] weight, long[] shape, float[] bias, params OnnxTestAttribute[] attributes)
    {
        var graph = new OnnxGraphWriter().Input("x", -1, -1, -1).Output("y").Weight("w", weight, shape);
        if (bias != null) graph.Weight("b", bias, bias.Length);
        return graph.Node(
            "ConvTranspose", "convt", bias == null ? new[] { "x", "w" } : new[] { "x", "w", "b" }, new[] { "y" },
            attributes);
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

    private static float[] Ones(int count)
    {
        var values = new float[count];
        Array.Fill(values, 1f);
        return values;
    }
}
