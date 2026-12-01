using System;
using CodeBrix.Ollama.ModelRunner;
using SilverAssertions;
using Xunit;

namespace CodeBrix.Ollama.ModelRunner.Tests;

/// <summary>
/// The convolution engine held to a plain reference on hundreds of random shapes, on every arithmetic path
/// and both widths of the vector path's tile.
/// </summary>
/// <remarks>
/// <para>
/// The engine is called directly here rather than through a graph, so that the tile width - which a graph
/// always runs at this processor's own - can be chosen, and so that one test covers hundreds of shapes in a
/// fraction of a second. Every output buffer starts full of NaN: the engine must write every element, as it
/// must for a buffer the arena hands back with old values in it, and one it missed would show as a NaN.
/// </para>
/// <para>
/// The random shapes cover strides, dilations, padding at either end (including more padding than the kernel
/// is long), groups, a depthwise layer with and without a channel multiplier, a missing bias, and for the
/// transposed form output padding and strides longer than the kernel's reach. The larger cases cross every
/// blocking boundary the engine has: a reduction longer than one panel, more output channels than one row
/// block, and more output positions than one piece of work.
/// </para>
/// </remarks>
public sealed class OnnxConvolutionTests
{
    private const double Bar = 2e-5;

    /// <summary>Random forward convolutions agree with the reference.</summary>
    /// <param name="kind">The arithmetic path.</param>
    /// <param name="columnVectors">The vector tile's width, in vectors.</param>
    /// <param name="threads">How many threads the engine may use.</param>
    [Theory]
    [InlineData("Scalar", 4, 1)]
    [InlineData("Vector", 4, 1)]
    [InlineData("Vector", 3, 1)]
    [InlineData("Vector", 4, 3)]
    [InlineData("Vector", 3, 3)]
    public void Compute_matches_the_reference_on_random_convolutions(string kind, int columnVectors, int threads)
    {
        //Arrange
        var random = new Random(20261130);
        var path = Enum.Parse<OnnxKernelKind>(kind);
        int cases = 0;

        //Act and assert
        while (cases < 300)
        {
            bool depthwise = random.Next(3) == 0;
            int group = random.Next(1, 4);
            int inputPerGroup = depthwise ? 1 : random.Next(1, 6);
            int outputPerGroup = random.Next(1, 10);
            int kernel = random.Next(1, 8);
            int stride = depthwise ? 1 : new[] { 1, 2, 3, 5 }[random.Next(4)];
            int dilation = new[] { 1, 2, 3 }[random.Next(3)];
            int padBegin = random.Next(0, kernel + 3);
            int padEnd = random.Next(0, kernel + 3);
            int length = random.Next(1, 50);
            int batch = random.Next(1, 3);
            if (length + padBegin + padEnd < ((kernel - 1) * dilation) + 1) continue;

            ForwardCase(
                random, path, columnVectors, threads, batch, group, inputPerGroup, outputPerGroup, kernel, stride,
                dilation, padBegin, padEnd, length, random.Next(2) == 0);
            cases++;
        }
    }

    /// <summary>Random transposed convolutions agree with the reference.</summary>
    /// <param name="kind">The arithmetic path.</param>
    /// <param name="columnVectors">The vector tile's width, in vectors.</param>
    /// <param name="threads">How many threads the engine may use.</param>
    [Theory]
    [InlineData("Scalar", 4, 1)]
    [InlineData("Vector", 4, 1)]
    [InlineData("Vector", 3, 1)]
    [InlineData("Vector", 4, 3)]
    [InlineData("Vector", 3, 3)]
    public void Compute_matches_the_reference_on_random_transposed_convolutions(
        string kind, int columnVectors, int threads)
    {
        //Arrange
        var random = new Random(20261201);
        var path = Enum.Parse<OnnxKernelKind>(kind);
        int cases = 0;

        //Act and assert
        while (cases < 300)
        {
            int group = random.Next(1, 4);
            int inputPerGroup = random.Next(1, 6);
            int outputPerGroup = random.Next(1, 10);
            int kernel = random.Next(1, 10);
            int stride = new[] { 1, 2, 3, 4, 8 }[random.Next(5)];
            int dilation = new[] { 1, 2, 3 }[random.Next(3)];
            int outputPadding = random.Next(0, Math.Max(stride, dilation));
            int padBegin = random.Next(0, kernel + 3);
            int padEnd = random.Next(0, kernel + 3);
            int length = random.Next(1, 40);
            int batch = random.Next(1, 3);
            int outputLength = (stride * (length - 1)) + outputPadding + ((kernel - 1) * dilation) + 1
                - padBegin - padEnd;
            if (outputLength < 1) continue;

            TransposedCase(
                random, path, columnVectors, threads, batch, group, inputPerGroup, outputPerGroup, kernel, stride,
                dilation, padBegin, padEnd, outputPadding, length, random.Next(2) == 0);
            cases++;
        }
    }

    /// <summary>
    /// Shapes that cross every blocking boundary - a reduction longer than one panel, more output channels
    /// than one row block, more output positions than one piece - agree with the reference.
    /// </summary>
    /// <param name="kind">The arithmetic path.</param>
    /// <param name="columnVectors">The vector tile's width, in vectors.</param>
    /// <param name="threads">How many threads the engine may use.</param>
    [Theory]
    [InlineData("Scalar", 4, 4)]
    [InlineData("Vector", 4, 1)]
    [InlineData("Vector", 4, 4)]
    [InlineData("Vector", 3, 4)]
    public void Compute_matches_the_reference_across_block_edges(string kind, int columnVectors, int threads)
    {
        //Arrange
        var random = new Random(7);
        var path = Enum.Parse<OnnxKernelKind>(kind);

        //Act and assert
        ForwardCase(random, path, columnVectors, threads, 2, 1, 130, 70, 3, 1, 1, 1, 1, 700, true);
        ForwardCase(random, path, columnVectors, threads, 1, 2, 150, 67, 5, 2, 2, 4, 3, 900, true);
        ForwardCase(random, path, columnVectors, threads, 1, 1, 600, 9, 1, 1, 1, 0, 0, 300, false);
        ForwardCase(random, path, columnVectors, threads, 1, 70, 1, 1, 7, 1, 9, 27, 27, 5000, true);
        TransposedCase(random, path, columnVectors, threads, 1, 1, 130, 70, 6, 3, 1, 2, 1, 2, 300, true);
        TransposedCase(random, path, columnVectors, threads, 2, 2, 90, 33, 16, 8, 1, 4, 4, 0, 70, true);
        TransposedCase(random, path, columnVectors, threads, 1, 1, 300, 5, 4, 2, 3, 1, 0, 1, 400, false);
    }

    /// <summary>An output position no tap reaches holds the bias alone, on every path.</summary>
    /// <param name="kind">The arithmetic path.</param>
    [Theory]
    [InlineData("Scalar")]
    [InlineData("Vector")]
    public void Compute_writes_the_bias_where_no_tap_reaches(string kind)
    {
        //Arrange
        var settings = new OnnxConvolutionSettings(true, -1, 4, 1, 0, 0, 1, 0);
        var weight = OnnxConvolutionWeight.Create(
            settings, new[] { 1f, 1f }, new long[] { 1, 1, 2 }, reason => new InvalidOperationException(reason));
        var output = new float[6];
        Array.Fill(output, float.NaN);

        //Act
        OnnxConvolution.Compute(new OnnxConvolutionJob(
            new[] { 1f, 2f }, weight, new[] { 0.25f }, output, 1, 2, 6, Enum.Parse<OnnxKernelKind>(kind), 1,
            OnnxConvolutionGemm.DefaultColumnVectors));

        //Assert
        weight.FillsBias.Should().BeTrue();
        output.Should().Equal(1.25f, 1.25f, 0.25f, 0.25f, 2.25f, 2.25f);
    }

    /// <summary>A depthwise convolution at a stride of one takes the direct path and keeps the stored weight.</summary>
    [Fact]
    public void Create_puts_a_depthwise_convolution_on_the_direct_path()
    {
        //Arrange
        var settings = new OnnxConvolutionSettings(false, 3, 1, 1, 1, 1, 2, 0);
        var stored = new float[] { 1, 2, 3, 4, 5, 6 };

        //Act
        var weight = OnnxConvolutionWeight.Create(
            settings, stored, new long[] { 2, 1, 3 }, reason => new InvalidOperationException(reason));

        //Assert
        weight.Direct.Should().BeSameAs(stored);
        weight.Phases.Should().BeNull();
    }

    /// <summary>
    /// A transposed convolution is split into one phase per remainder of the stride that some tap reaches,
    /// each tap reading a fixed distance back along the input.
    /// </summary>
    [Fact]
    public void Create_splits_a_transposed_convolution_into_phases()
    {
        //Arrange
        var settings = new OnnxConvolutionSettings(true, 16, 8, 1, 4, 4, 1, 0);

        //Act
        var weight = OnnxConvolutionWeight.Create(
            settings, new float[16], new long[] { 1, 1, 16 }, reason => new InvalidOperationException(reason));

        //Assert
        weight.Phases.Should().HaveCount(8);
        weight.FillsBias.Should().BeFalse();
        for (int r = 0; r < 8; r++)
        {
            weight.Phases[r].OutputStride.Should().Be(8);
            weight.Phases[r].OutputOffset.Should().Be(r - 4);
            weight.Phases[r].TapOffsets.Should().Equal(0, -1);
        }
    }

    private static void ForwardCase(
        Random random, OnnxKernelKind kind, int columnVectors, int threads, int batch, int group,
        int inputPerGroup, int outputPerGroup, int kernel, int stride, int dilation, int padBegin, int padEnd,
        int length, bool withBias)
    {
        int channels = inputPerGroup * group;
        int outputs = outputPerGroup * group;
        float[] x = Values(random, batch * channels * length);
        float[] w = Values(random, outputs * inputPerGroup * kernel);
        float[] bias = withBias ? Values(random, outputs) : null;
        var settings = new OnnxConvolutionSettings(false, kernel, stride, dilation, padBegin, padEnd, group, 0);

        float[] expected = OnnxConvolutionReference.Conv(
            x, batch, channels, length, w, outputs, kernel, bias, stride, dilation, padBegin, padEnd, group,
            out int outputLength);
        float[] actual = Compute(
            settings, x, batch, length, w, new long[] { outputs, inputPerGroup, kernel }, bias, kind,
            columnVectors, threads, outputLength);

        double difference = OnnxConvolutionReference.RelativeDifference(expected, actual);
        difference.Should().BeLessThan(
            Bar, Describe("Conv", batch, group, inputPerGroup, outputPerGroup, kernel, stride, dilation, padBegin, padEnd, 0, length));
    }

    private static void TransposedCase(
        Random random, OnnxKernelKind kind, int columnVectors, int threads, int batch, int group,
        int inputPerGroup, int outputPerGroup, int kernel, int stride, int dilation, int padBegin, int padEnd,
        int outputPadding, int length, bool withBias)
    {
        int channels = inputPerGroup * group;
        int outputs = outputPerGroup * group;
        float[] x = Values(random, batch * channels * length);
        float[] w = Values(random, channels * outputPerGroup * kernel);
        float[] bias = withBias ? Values(random, outputs) : null;
        var settings = new OnnxConvolutionSettings(
            true, kernel, stride, dilation, padBegin, padEnd, group, outputPadding);

        float[] expected = OnnxConvolutionReference.ConvTranspose(
            x, batch, channels, length, w, outputPerGroup, kernel, bias, stride, dilation, padBegin, padEnd,
            outputPadding, group, out int outputLength);
        float[] actual = Compute(
            settings, x, batch, length, w, new long[] { channels, outputPerGroup, kernel }, bias, kind,
            columnVectors, threads, outputLength);

        double difference = OnnxConvolutionReference.RelativeDifference(expected, actual);
        difference.Should().BeLessThan(
            Bar, Describe("ConvTranspose", batch, group, inputPerGroup, outputPerGroup, kernel, stride, dilation, padBegin, padEnd, outputPadding, length));
    }

    private static float[] Compute(
        OnnxConvolutionSettings settings, float[] x, int batch, int length, float[] w, long[] shape, float[] bias,
        OnnxKernelKind kind, int columnVectors, int threads, int expectedLength)
    {
        var weight = OnnxConvolutionWeight.Create(settings, w, shape, reason => new InvalidOperationException(reason));
        int outputLength = (int)weight.OutputLength(length);
        outputLength.Should().Be(expectedLength);
        var output = new float[batch * weight.OutputChannels * outputLength];
        Array.Fill(output, float.NaN);
        OnnxConvolution.Compute(new OnnxConvolutionJob(
            x, weight, bias, output, batch, length, outputLength, kind, threads, columnVectors));
        return output;
    }

    private static float[] Values(Random random, int count)
    {
        var values = new float[count];
        for (int i = 0; i < count; i++) values[i] = (float)((random.NextDouble() * 2) - 1);
        return values;
    }

    private static string Describe(
        string op, int batch, int group, int inputPerGroup, int outputPerGroup, int kernel, int stride,
        int dilation, int padBegin, int padEnd, int outputPadding, int length) =>
        $"{op} n={batch} group={group} c/g={inputPerGroup} m/g={outputPerGroup} k={kernel} s={stride} d={dilation}"
        + $" pads=[{padBegin},{padEnd}] op={outputPadding} l={length}";
}
