using System;
using System.Collections.Generic;
using System.Text.Json;
using System.Threading.Tasks;

namespace CodeBrix.Ollama.EndToEnd.Tests;

/// <summary>
/// A PLAIN reference implementation of SNAC's decoder - <c>quantizer.from_codes</c> then <c>decoder</c> - written
/// straight from the publisher's PyTorch modules, with ordinary loops in double precision, so that the exported
/// graph running on the managed ONNX interpreter can be held to something that shares no code with either.
/// </summary>
/// <remarks>
/// <para>
/// WHAT IT FOLLOWS, module for module (hubertsiuzdak/snac at 8f79a718: <c>snac.py</c>, <c>vq.py</c>,
/// <c>layers.py</c>). <c>ResidualVectorQuantize.from_codes</c>: per quantizer, <c>F.embedding</c> into its
/// codebook (not normalized on decode), <c>out_proj</c> (a weight-normalized one-tap convolution with bias),
/// <c>repeat_interleave(stride)</c>, summed. <c>Decoder</c>: a depthwise seven-tap convolution and a one-tap
/// convolution (or one seven-tap convolution when not depthwise); then per rate a <c>DecoderBlock</c> -
/// <c>Snake1d</c>, <c>WNConvTranspose1d(k = 2s, stride s, padding ceil(s/2), output_padding s % 2)</c>,
/// <c>NoiseBlock</c> (<c>x + noise * linear(x)</c>, a bias-free one-tap convolution), and three
/// <c>ResidualUnit</c>s dilated 1, 3 and 9 (<c>x + conv1(snake(conv7(snake(x))))</c>, the seven-tap one depthwise
/// when the model is); then <c>Snake1d</c>, a seven-tap convolution to one channel, and <c>tanh</c>.
/// <c>Snake1d</c> is <c>x + (alpha + 1e-9)^-1 * sin(alpha * x)^2</c>. Every convolution is weight-normalized:
/// <c>w = g * v / ||v||</c> with the norm over every dimension but the first - the output channel of a
/// convolution, the INPUT channel of a transposed one, since PyTorch's <c>weight_norm</c> uses dimension 0 for
/// both.
/// </para>
/// <para>
/// THE NAMES are the publisher's module paths, read with either weight-norm naming
/// (<c>parametrizations.weight.original0/1</c> or <c>weight_g/weight_v</c>) or as a plain <c>weight</c>. Nothing
/// here comes from CodeBrix.Ollama.ModelManager's layout or graph builder, on purpose.
/// </para>
/// </remarks>
public sealed class SnacReferenceDecoder
{
    private static readonly int[] Dilations = { 1, 3, 9 };

    private readonly IReadOnlyDictionary<string, ReferenceTensor> weights;
    private readonly int latentDim;
    private readonly int decoderDim;
    private readonly int codebookDim;
    private readonly int[] decoderRates;
    private readonly int[] vqStrides;
    private readonly bool noise;
    private readonly bool depthwise;

    /// <summary>Creates the decoder for a configuration and its weights.</summary>
    /// <param name="configJson">The model's <c>config.json</c>.</param>
    /// <param name="weights">Every tensor the decoder reads, by its checkpoint name.</param>
    public SnacReferenceDecoder(string configJson, IReadOnlyDictionary<string, ReferenceTensor> weights)
    {
        this.weights = weights;
        using JsonDocument document = JsonDocument.Parse(configJson);
        JsonElement root = document.RootElement;

        int encoderDim = root.GetProperty("encoder_dim").GetInt32();
        int encoderRates = root.GetProperty("encoder_rates").GetArrayLength();
        latentDim = root.TryGetProperty("latent_dim", out JsonElement latent) && latent.ValueKind == JsonValueKind.Number
            ? latent.GetInt32()
            : encoderDim << encoderRates;
        decoderDim = root.GetProperty("decoder_dim").GetInt32();
        codebookDim = root.GetProperty("codebook_dim").GetInt32();
        decoderRates = Ints(root.GetProperty("decoder_rates"));
        vqStrides = Ints(root.GetProperty("vq_strides"));
        noise = root.GetProperty("noise").GetBoolean();
        depthwise = root.GetProperty("depthwise").GetBoolean();

        if (root.TryGetProperty("attn_window_size", out JsonElement attention) && attention.ValueKind != JsonValueKind.Null)
        {
            throw new NotSupportedException("The reference decoder has no local attention layer.");
        }
    }

    /// <summary>The noise length of each decoder block, per coarsest code: <c>vq_strides[0]</c> times the rates so far.</summary>
    /// <returns>One length per block.</returns>
    public long[] NoiseLengthsPerT0()
    {
        long[] lengths = new long[decoderRates.Length];
        long length = vqStrides[0];
        for (int i = 0; i < decoderRates.Length; i++)
        {
            length *= decoderRates[i];
            lengths[i] = length;
        }

        return lengths;
    }

    /// <summary>Decodes codes into audio.</summary>
    /// <param name="codes">One array per quantizer, coarsest first.</param>
    /// <param name="blockNoise">One array per decoder block: the standard normal noise its <c>NoiseBlock</c> draws.</param>
    /// <returns>The audio, one channel.</returns>
    public float[] Decode(IReadOnlyList<long[]> codes, IReadOnlyList<float[]> blockNoise)
    {
        int length = codes[0].Length * vqStrides[0];
        double[][] z = Zeros(latentDim, length);

        for (int q = 0; q < vqStrides.Length; q++)
        {
            string module = "quantizer.quantizers." + q;
            ReferenceTensor book = weights[module + ".codebook.weight"];
            long[] level = codes[q];

            double[][] embedded = Zeros(codebookDim, level.Length);
            for (int t = 0; t < level.Length; t++)
            {
                for (int d = 0; d < codebookDim; d++)
                {
                    embedded[d][t] = book.Values[level[t] * codebookDim + d];
                }
            }

            double[][] projected = Conv(embedded, module + ".out_proj", 0, 1, 1);
            int stride = vqStrides[q];
            for (int c = 0; c < latentDim; c++)
            {
                for (int t = 0; t < level.Length; t++)
                {
                    for (int r = 0; r < stride; r++) z[c][t * stride + r] += projected[c][t];
                }
            }
        }

        double[][] x;
        int next;
        if (depthwise)
        {
            x = Conv(z, "decoder.model.0", 3, 1, latentDim);
            x = Conv(x, "decoder.model.1", 0, 1, 1);
            next = 2;
        }
        else
        {
            x = Conv(z, "decoder.model.0", 3, 1, 1);
            next = 1;
        }

        for (int i = 0; i < decoderRates.Length; i++)
        {
            string block = "decoder.model." + (next + i) + ".block.";
            int stride = decoderRates[i];

            x = Snake(x, block + "0");
            x = ConvTranspose(x, block + "1", stride, (stride + 1) / 2, stride % 2);

            int unit = 2;
            if (noise)
            {
                double[][] h = Conv(x, block + "2.linear", 0, 1, 1);
                float[] n = blockNoise[i];
                if (n.Length != x[0].Length) throw new ArgumentException($"Block {i}'s noise is {n.Length} long, not {x[0].Length}.");

                for (int c = 0; c < x.Length; c++)
                {
                    for (int t = 0; t < n.Length; t++) x[c][t] += n[t] * h[c][t];
                }

                unit = 3;
            }

            foreach (int dilation in Dilations)
            {
                x = Residual(x, block + unit, dilation);
                unit++;
            }
        }

        int last = next + decoderRates.Length;
        x = Snake(x, "decoder.model." + last);
        x = Conv(x, "decoder.model." + (last + 1), 3, 1, 1);

        float[] audio = new float[x[0].Length];
        for (int t = 0; t < audio.Length; t++) audio[t] = (float)Math.Tanh(x[0][t]);
        return audio;
    }

    private double[][] Residual(double[][] x, string module, int dilation)
    {
        string block = module + ".block.";
        double[][] y = Snake(x, block + "0");
        y = Conv(y, block + "1", 3 * dilation, dilation, depthwise ? x.Length : 1);
        y = Snake(y, block + "2");
        y = Conv(y, block + "3", 0, 1, 1);

        if (y[0].Length != x[0].Length) throw new InvalidOperationException($"{module} changed the length.");

        for (int c = 0; c < x.Length; c++)
        {
            for (int t = 0; t < y[c].Length; t++) y[c][t] += x[c][t];
        }

        return y;
    }

    private double[][] Snake(double[][] x, string module)
    {
        float[] alpha = weights[module + ".alpha"].Values;
        double[][] y = new double[x.Length][];

        for (int c = 0; c < x.Length; c++)
        {
            double a = alpha[c];
            double reciprocal = 1.0 / (a + 1e-9);
            y[c] = new double[x[c].Length];
            for (int t = 0; t < x[c].Length; t++)
            {
                double s = Math.Sin(a * x[c][t]);
                y[c][t] = x[c][t] + reciprocal * s * s;
            }
        }

        return y;
    }

    /// <summary>A one-dimensional convolution, stride one: <c>out[o, t] = b[o] + sum w[o, i, k] * x[g*I + i, t - p + k*d]</c>.</summary>
    private double[][] Conv(double[][] x, string module, int padding, int dilation, int groups)
    {
        (double[] w, IReadOnlyList<long> shape) = Weight(module);
        int outputs = (int)shape[0];
        int perGroupIn = (int)shape[1];
        int kernel = (int)shape[2];
        int inputs = x.Length;
        if (perGroupIn * groups != inputs) throw new ArgumentException($"{module} reads {perGroupIn * groups} channels, not {inputs}.");

        int perGroupOut = outputs / groups;
        int length = x[0].Length;
        int outLength = length + 2 * padding - dilation * (kernel - 1);
        double[] bias = Bias(module, outputs);
        double[][] y = new double[outputs][];

        Parallel.For(0, outputs, o =>
        {
            double[] acc = new double[outLength];
            Array.Fill(acc, bias[o]);
            int group = o / perGroupOut;

            for (int i = 0; i < perGroupIn; i++)
            {
                double[] row = x[group * perGroupIn + i];
                for (int k = 0; k < kernel; k++)
                {
                    double weight = w[((long)o * perGroupIn + i) * kernel + k];
                    int shift = k * dilation - padding;
                    int from = Math.Max(0, -shift);
                    int to = Math.Min(outLength, length - shift);
                    for (int t = from; t < to; t++) acc[t] += weight * row[t + shift];
                }
            }

            y[o] = acc;
        });

        return y;
    }

    /// <summary>
    /// A transposed convolution: every input position <c>s</c> adds <c>x[i, s] * w[i, o, k]</c> to output position
    /// <c>s * stride - padding + k</c>; the output is <c>(L - 1) * stride - 2 * padding + K + outputPadding</c> long.
    /// </summary>
    private double[][] ConvTranspose(double[][] x, string module, int stride, int padding, int outputPadding)
    {
        (double[] w, IReadOnlyList<long> shape) = Weight(module);
        int inputs = (int)shape[0];
        int outputs = (int)shape[1];
        int kernel = (int)shape[2];
        if (inputs != x.Length) throw new ArgumentException($"{module} reads {inputs} channels, not {x.Length}.");

        int length = x[0].Length;
        int outLength = (length - 1) * stride - 2 * padding + kernel + outputPadding;
        double[] bias = Bias(module, outputs);
        double[][] y = new double[outputs][];

        Parallel.For(0, outputs, o =>
        {
            double[] acc = new double[outLength];
            Array.Fill(acc, bias[o]);

            for (int i = 0; i < inputs; i++)
            {
                double[] row = x[i];
                for (int k = 0; k < kernel; k++)
                {
                    double weight = w[((long)i * outputs + o) * kernel + k];
                    for (int s = 0; s < length; s++)
                    {
                        int t = s * stride - padding + k;
                        if (t >= 0 && t < outLength) acc[t] += weight * row[s];
                    }
                }
            }

            y[o] = acc;
        });

        return y;
    }

    /// <summary>A layer's weight, weight-normalized when the checkpoint holds it as a magnitude and a direction.</summary>
    private (double[] Weight, IReadOnlyList<long> Shape) Weight(string module)
    {
        if (weights.TryGetValue(module + ".weight", out ReferenceTensor plain))
        {
            return (Widen(plain.Values), plain.Shape);
        }

        ReferenceTensor g;
        ReferenceTensor v;
        if (weights.TryGetValue(module + ".parametrizations.weight.original0", out g))
        {
            v = weights[module + ".parametrizations.weight.original1"];
        }
        else
        {
            g = weights[module + ".weight_g"];
            v = weights[module + ".weight_v"];
        }

        int first = (int)v.Shape[0];
        int slice = v.Values.Length / first;
        double[] w = new double[v.Values.Length];

        for (int d = 0; d < first; d++)
        {
            double norm = 0;
            for (int j = 0; j < slice; j++)
            {
                double value = v.Values[d * slice + j];
                norm += value * value;
            }

            double scale = g.Values[d] / Math.Sqrt(norm);
            for (int j = 0; j < slice; j++) w[d * slice + j] = v.Values[d * slice + j] * scale;
        }

        return (w, v.Shape);
    }

    private double[] Bias(string module, int outputs)
    {
        double[] bias = new double[outputs];
        if (weights.TryGetValue(module + ".bias", out ReferenceTensor tensor))
        {
            for (int o = 0; o < outputs; o++) bias[o] = tensor.Values[o];
        }

        return bias;
    }

    private static double[] Widen(float[] values)
    {
        double[] wide = new double[values.Length];
        for (int i = 0; i < values.Length; i++) wide[i] = values[i];
        return wide;
    }

    private static double[][] Zeros(int channels, int length)
    {
        double[][] x = new double[channels][];
        for (int c = 0; c < channels; c++) x[c] = new double[length];
        return x;
    }

    private static int[] Ints(JsonElement array)
    {
        int[] values = new int[array.GetArrayLength()];
        int i = 0;
        foreach (JsonElement item in array.EnumerateArray()) values[i++] = item.GetInt32();
        return values;
    }
}
