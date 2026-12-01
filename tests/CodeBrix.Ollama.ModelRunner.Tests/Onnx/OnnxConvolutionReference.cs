namespace CodeBrix.Ollama.ModelRunner.Tests;

/// <summary>
/// The one-dimensional <c>Conv</c> and <c>ConvTranspose</c> written out as plainly as the ONNX specification
/// states them, summed in double precision, for the engine's own arithmetic to be held to.
/// </summary>
/// <remarks>
/// It deliberately shares nothing with the engine. In particular the transposed form is written SCATTERED -
/// every input position adds its contribution into the output positions it reaches - which is the
/// definition, while the engine computes it gathered, phase by phase. Two different routes to one answer are
/// what make a comparison of them worth something.
/// </remarks>
internal static class OnnxConvolutionReference
{
    /// <summary>A <c>Conv</c> of x [n, c, l] by w [m, c / group, k], with an optional bias of m.</summary>
    /// <param name="x">The input.</param>
    /// <param name="n">The batch.</param>
    /// <param name="c">The input channels.</param>
    /// <param name="l">The input length.</param>
    /// <param name="w">The weight.</param>
    /// <param name="m">The output channels.</param>
    /// <param name="k">The kernel length.</param>
    /// <param name="bias">The bias, or <see langword="null"/>.</param>
    /// <param name="stride">The stride.</param>
    /// <param name="dilation">The dilation.</param>
    /// <param name="padBegin">The padding at the start.</param>
    /// <param name="padEnd">The padding at the end.</param>
    /// <param name="group">The number of groups.</param>
    /// <param name="outputLength">The output's length.</param>
    /// <returns>The output, [n, m, outputLength].</returns>
    internal static float[] Conv(
        float[] x, int n, int c, int l, float[] w, int m, int k, float[] bias, int stride, int dilation,
        int padBegin, int padEnd, int group, out int outputLength)
    {
        int reach = ((k - 1) * dilation) + 1;
        outputLength = ((l + padBegin + padEnd - reach) / stride) + 1;
        int inputPerGroup = c / group;
        int outputPerGroup = m / group;
        float[] y = new float[n * m * outputLength];
        for (int b = 0; b < n; b++)
        {
            for (int o = 0; o < m; o++)
            {
                int g = o / outputPerGroup;
                for (int t = 0; t < outputLength; t++)
                {
                    double sum = bias == null ? 0.0 : bias[o];
                    for (int ci = 0; ci < inputPerGroup; ci++)
                    {
                        for (int tap = 0; tap < k; tap++)
                        {
                            int position = (t * stride) + (tap * dilation) - padBegin;
                            if (position < 0 || position >= l) continue;

                            sum += (double)w[(((o * inputPerGroup) + ci) * k) + tap]
                                * x[(((b * c) + (g * inputPerGroup) + ci) * l) + position];
                        }
                    }

                    y[(((b * m) + o) * outputLength) + t] = (float)sum;
                }
            }
        }

        return y;
    }

    /// <summary>
    /// A <c>ConvTranspose</c> of x [n, c, l] by w [c, outputPerGroup, k], with an optional bias of
    /// outputPerGroup * group, scattered.
    /// </summary>
    /// <param name="x">The input.</param>
    /// <param name="n">The batch.</param>
    /// <param name="c">The input channels.</param>
    /// <param name="l">The input length.</param>
    /// <param name="w">The weight.</param>
    /// <param name="outputPerGroup">The output channels of each group.</param>
    /// <param name="k">The kernel length.</param>
    /// <param name="bias">The bias, or <see langword="null"/>.</param>
    /// <param name="stride">The stride.</param>
    /// <param name="dilation">The dilation.</param>
    /// <param name="padBegin">The padding at the start.</param>
    /// <param name="padEnd">The padding at the end.</param>
    /// <param name="outputPadding">The output padding.</param>
    /// <param name="group">The number of groups.</param>
    /// <param name="outputLength">The output's length.</param>
    /// <returns>The output, [n, outputPerGroup * group, outputLength].</returns>
    internal static float[] ConvTranspose(
        float[] x, int n, int c, int l, float[] w, int outputPerGroup, int k, float[] bias, int stride,
        int dilation, int padBegin, int padEnd, int outputPadding, int group, out int outputLength)
    {
        int reach = ((k - 1) * dilation) + 1;
        outputLength = (stride * (l - 1)) + outputPadding + reach - padBegin - padEnd;
        int m = outputPerGroup * group;
        int inputPerGroup = c / group;
        double[] sums = new double[n * m * outputLength];
        for (int b = 0; b < n; b++)
        {
            for (int o = 0; o < m; o++)
            {
                for (int t = 0; t < outputLength; t++)
                {
                    sums[(((b * m) + o) * outputLength) + t] = bias == null ? 0.0 : bias[o];
                }
            }

            for (int ci = 0; ci < c; ci++)
            {
                int g = ci / inputPerGroup;
                for (int i = 0; i < l; i++)
                {
                    double value = x[(((b * c) + ci) * l) + i];
                    for (int o = 0; o < outputPerGroup; o++)
                    {
                        for (int tap = 0; tap < k; tap++)
                        {
                            int t = (i * stride) + (tap * dilation) - padBegin;
                            if (t < 0 || t >= outputLength) continue;

                            int channel = (g * outputPerGroup) + o;
                            sums[(((b * m) + channel) * outputLength) + t] +=
                                value * w[(((ci * outputPerGroup) + o) * k) + tap];
                        }
                    }
                }
            }
        }

        float[] y = new float[sums.Length];
        for (int i = 0; i < y.Length; i++) y[i] = (float)sums[i];
        return y;
    }

    /// <summary>The largest difference between two arrays, as a fraction of the largest magnitude in the first.</summary>
    /// <param name="expected">The reference.</param>
    /// <param name="actual">What the engine computed.</param>
    /// <returns>The relative difference; nought for two empty arrays.</returns>
    internal static double RelativeDifference(float[] expected, float[] actual)
    {
        double largest = 0;
        double difference = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            largest = System.Math.Max(largest, System.Math.Abs((double)expected[i]));
            difference = System.Math.Max(difference, System.Math.Abs((double)expected[i] - actual[i]));
        }

        if (double.IsNaN(difference)) return double.NaN;
        return largest == 0 ? difference : difference / largest;
    }
}
