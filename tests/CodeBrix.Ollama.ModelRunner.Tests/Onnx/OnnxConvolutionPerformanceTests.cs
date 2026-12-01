using System;
using System.Diagnostics;
using System.Globalization;
using CodeBrix.Ollama.ModelRunner;
using SilverAssertions;
using Xunit;

namespace CodeBrix.Ollama.ModelRunner.Tests;

/// <summary>
/// A coarse look at how fast the convolutions an audio decoder spends its time in actually run, on the
/// machine the suite is running on. Gated by <see cref="TestGates.PerformanceTests"/>.
/// </summary>
/// <remarks>
/// <para>
/// THESE ARE NOT HARD TESTS. They print what they measured - milliseconds, and the arithmetic rate that works
/// out to - at the engine's default thread count and at one thread, and they hold the result to nothing but
/// being the right answer at a handful of positions checked against the definition. A number to compare
/// between changes on one machine, not a bar to pass.
/// </para>
/// <para>
/// The shapes are a SNAC decoder's widest upsampling layer, 1024 channels to 512 with a kernel of sixteen at a
/// stride of eight, over an input of 2,000 positions (about forty seconds of audio's worth of frames); a
/// depthwise layer of kernel seven over 512 channels of 64,000 positions; and a pointwise layer of 512
/// channels over 8,000.
/// </para>
/// </remarks>
public sealed class OnnxConvolutionPerformanceTests
{
    private readonly ITestOutputHelper _output;

    /// <summary>Creates the test class.</summary>
    /// <param name="output">Where the measurements are written.</param>
    public OnnxConvolutionPerformanceTests(ITestOutputHelper output) => _output = output;

    /// <summary>Times the widest transposed convolution of a SNAC decoder.</summary>
    [EnvGatedFact(TestGates.PerformanceTests)]
    public void Compute_times_a_wide_upsampling_layer()
    {
        //Arrange
        const int Channels = 1024, PerGroup = 512, Kernel = 16, Stride = 8, Pad = 4, Length = 2000;
        var random = new Random(1);
        float[] x = Values(random, Channels * Length);
        float[] w = Values(random, Channels * PerGroup * Kernel);
        float[] bias = Values(random, PerGroup);
        var settings = new OnnxConvolutionSettings(true, Kernel, Stride, 1, Pad, Pad, 1, 0);
        var weight = OnnxConvolutionWeight.Create(
            settings, w, new long[] { Channels, PerGroup, Kernel }, reason => new InvalidOperationException(reason));
        int outputLength = (int)weight.OutputLength(Length);
        float[] y = new float[PerGroup * outputLength];

        //Act
        Time("ConvTranspose 1024->512 k16 s8 L=2000", (double)Channels * PerGroup * Kernel * Length, threads =>
            OnnxConvolution.Compute(Job(x, weight, bias, y, Length, outputLength, threads)));

        //Assert
        for (int check = 0; check < 64; check++)
        {
            int o = random.Next(PerGroup);
            int t = random.Next(outputLength);
            double sum = bias[o];
            for (int k = 0; k < Kernel; k++)
            {
                int shifted = t + Pad - k;
                if (shifted < 0 || shifted % Stride != 0 || shifted / Stride >= Length) continue;
                for (int c = 0; c < Channels; c++)
                {
                    sum += (double)x[(c * Length) + (shifted / Stride)] * w[(((c * PerGroup) + o) * Kernel) + k];
                }
            }

            Math.Abs(sum - y[(o * outputLength) + t]).Should().BeLessThan(1e-3);
        }
    }

    /// <summary>Times a long depthwise layer of kernel seven.</summary>
    [EnvGatedFact(TestGates.PerformanceTests)]
    public void Compute_times_a_long_depthwise_layer()
    {
        //Arrange
        const int Channels = 512, Kernel = 7, Pad = 3, Length = 64000;
        var random = new Random(2);
        float[] x = Values(random, Channels * Length);
        float[] w = Values(random, Channels * Kernel);
        float[] bias = Values(random, Channels);
        var settings = new OnnxConvolutionSettings(false, Kernel, 1, 1, Pad, Pad, Channels, 0);
        var weight = OnnxConvolutionWeight.Create(
            settings, w, new long[] { Channels, 1, Kernel }, reason => new InvalidOperationException(reason));
        float[] y = new float[Channels * Length];

        //Act
        Time("Conv depthwise 512 x 64000 k7", (double)Channels * Length * Kernel, threads =>
            OnnxConvolution.Compute(Job(x, weight, bias, y, Length, Length, threads)));

        //Assert
        weight.Direct.Should().NotBeNull();
        for (int check = 0; check < 64; check++)
        {
            int o = random.Next(Channels);
            int t = check < 4 ? check : random.Next(Length);
            double sum = bias[o];
            for (int k = 0; k < Kernel; k++)
            {
                int at = t + k - Pad;
                if (at >= 0 && at < Length) sum += (double)w[(o * Kernel) + k] * x[(o * Length) + at];
            }

            Math.Abs(sum - y[(o * Length) + t]).Should().BeLessThan(1e-4);
        }
    }

    /// <summary>Times a pointwise layer of 512 channels.</summary>
    [EnvGatedFact(TestGates.PerformanceTests)]
    public void Compute_times_a_pointwise_layer()
    {
        //Arrange
        const int Channels = 512, Length = 8000;
        var random = new Random(3);
        float[] x = Values(random, Channels * Length);
        float[] w = Values(random, Channels * Channels);
        float[] bias = Values(random, Channels);
        var settings = new OnnxConvolutionSettings(false, 1, 1, 1, 0, 0, 1, 0);
        var weight = OnnxConvolutionWeight.Create(
            settings, w, new long[] { Channels, Channels, 1 }, reason => new InvalidOperationException(reason));
        float[] y = new float[Channels * Length];

        //Act
        Time("Conv pointwise 512->512 L=8000", (double)Channels * Channels * Length, threads =>
            OnnxConvolution.Compute(Job(x, weight, bias, y, Length, Length, threads)));

        //Assert
        for (int check = 0; check < 64; check++)
        {
            int o = random.Next(Channels);
            int t = random.Next(Length);
            double sum = bias[o];
            for (int c = 0; c < Channels; c++) sum += (double)w[(o * Channels) + c] * x[(c * Length) + t];
            Math.Abs(sum - y[(o * Length) + t]).Should().BeLessThan(1e-3);
        }
    }

    private void Time(string what, double multiplies, Action<int> run)
    {
        int threads = OnnxExecutionSettings.DefaultThreads();
        foreach (int count in new[] { threads, 1 })
        {
            run(count);
            double best = double.MaxValue;
            for (int repeat = 0; repeat < 3; repeat++)
            {
                var clock = Stopwatch.StartNew();
                run(count);
                best = Math.Min(best, clock.Elapsed.TotalMilliseconds);
            }

            _output.WriteLine(string.Format(
                CultureInfo.InvariantCulture, "{0}: {1:F1} ms at {2} thread(s), {3:F1} GFLOP/s ({4})",
                what, best, count, 2 * multiplies / (best * 1e6), OnnxExecutionSettings.Widest()));
        }
    }

    private static OnnxConvolutionJob Job(
        float[] x, OnnxConvolutionWeight weight, float[] bias, float[] y, int length, int outputLength, int threads) =>
        new OnnxConvolutionJob(
            x, weight, bias, y, 1, length, outputLength, OnnxExecutionSettings.Widest(), threads,
            OnnxConvolutionGemm.DefaultColumnVectors);

    private static float[] Values(Random random, int count)
    {
        var values = new float[count];
        for (int i = 0; i < count; i++) values[i] = (float)((random.NextDouble() * 2) - 1);
        return values;
    }
}
