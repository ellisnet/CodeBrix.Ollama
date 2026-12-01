using System;
using System.Collections.Generic;
using System.IO;
using System.Text.Json;

namespace CodeBrix.Ollama.EndToEnd.Tests;

/// <summary>
/// A small SNAC checkpoint made up for the cross-check: a configuration of the same shape as the published
/// 24 kHz model, every tensor its DECODER reads named as the publisher's modules name them, deterministic
/// values for each, and a writer for the <c>config.json</c> and <c>model.safetensors</c> the store's export reads.
/// </summary>
/// <remarks>
/// The encoder and each quantizer's <c>in_proj</c> are left out: decoding never reads them, and the export
/// accepts a checkpoint without them. The names are worked out here from the module tree of the publisher's
/// <c>layers.py</c> - not from the export's own layout - so a naming mistake on either side shows up as a refusal.
/// </remarks>
public sealed class SyntheticSnacCheckpoint
{
    private readonly int latentDim;
    private readonly int decoderDim;
    private readonly int codebookSize;
    private readonly int codebookDim;
    private readonly int[] vqStrides;
    private readonly int[] decoderRates;
    private readonly bool depthwise;
    private readonly bool legacyNames;
    private ulong state;

    /// <summary>Makes a checkpoint.</summary>
    /// <param name="encoderRates">The encoder's rates; their product is the hop length.</param>
    /// <param name="decoderRates">The decoder's rates; their product must be the same.</param>
    /// <param name="depthwise">Whether the model is depthwise, like the published one.</param>
    /// <param name="legacyNames">Name weight-normalized layers <c>weight_g/weight_v</c> rather than <c>parametrizations</c>.</param>
    /// <param name="seed">The seed of the values.</param>
    public SyntheticSnacCheckpoint(int[] encoderRates, int[] decoderRates, bool depthwise, bool legacyNames, ulong seed)
    {
        const int encoderDim = 4;
        latentDim = encoderDim << encoderRates.Length;
        decoderDim = 32;
        codebookSize = 16;
        codebookDim = 3;
        vqStrides = new[] { 4, 2, 1 };
        this.decoderRates = decoderRates;
        this.depthwise = depthwise;
        this.legacyNames = legacyNames;
        state = seed;

        ConfigJson = JsonSerializer.Serialize(new Dictionary<string, object>
        {
            ["sampling_rate"] = 8000,
            ["encoder_dim"] = encoderDim,
            ["encoder_rates"] = encoderRates,
            ["decoder_dim"] = decoderDim,
            ["decoder_rates"] = decoderRates,
            ["attn_window_size"] = null,
            ["codebook_size"] = codebookSize,
            ["codebook_dim"] = codebookDim,
            ["vq_strides"] = vqStrides,
            ["noise"] = true,
            ["depthwise"] = depthwise,
        });

        Tensors = new Dictionary<string, ReferenceTensor>(StringComparer.Ordinal);
        Build();
    }

    /// <summary>The model's <c>config.json</c>.</summary>
    public string ConfigJson { get; }

    /// <summary>Every tensor, by checkpoint name.</summary>
    public Dictionary<string, ReferenceTensor> Tensors { get; }

    /// <summary>The entries in each codebook.</summary>
    public int CodebookSize => codebookSize;

    /// <summary>Writes <c>config.json</c> and <c>model.safetensors</c> into a folder.</summary>
    /// <param name="directory">The folder.</param>
    public void WriteTo(string directory)
    {
        File.WriteAllText(Path.Combine(directory, "config.json"), ConfigJson);

        using MemoryStream data = new MemoryStream();
        using MemoryStream header = new MemoryStream();
        using (Utf8JsonWriter json = new Utf8JsonWriter(header))
        {
            json.WriteStartObject();
            foreach (KeyValuePair<string, ReferenceTensor> entry in Tensors)
            {
                long start = data.Length;
                byte[] bytes = new byte[entry.Value.Values.Length * sizeof(float)];
                Buffer.BlockCopy(entry.Value.Values, 0, bytes, 0, bytes.Length);
                data.Write(bytes, 0, bytes.Length);

                json.WriteStartObject(entry.Key);
                json.WriteString("dtype", "F32");
                json.WriteStartArray("shape");
                foreach (long dimension in entry.Value.Shape) json.WriteNumberValue(dimension);
                json.WriteEndArray();
                json.WriteStartArray("data_offsets");
                json.WriteNumberValue(start);
                json.WriteNumberValue(data.Length);
                json.WriteEndArray();
                json.WriteEndObject();
            }

            json.WriteEndObject();
        }

        using FileStream file = new FileStream(Path.Combine(directory, "model.safetensors"), FileMode.Create, FileAccess.Write);
        file.Write(BitConverter.GetBytes((ulong)header.Length));
        header.WriteTo(file);
        data.WriteTo(file);
    }

    private void Build()
    {
        for (int q = 0; q < vqStrides.Length; q++)
        {
            string module = "quantizer.quantizers." + q;
            Add(module + ".codebook.weight", Uniform(-1, 1), codebookSize, codebookDim);
            AddConv(module + ".out_proj", latentDim, codebookDim, 1, true);
        }

        int next;
        if (depthwise)
        {
            AddConv("decoder.model.0", latentDim, 1, 7, true);
            AddConv("decoder.model.1", decoderDim, latentDim, 1, true);
            next = 2;
        }
        else
        {
            AddConv("decoder.model.0", decoderDim, latentDim, 7, true);
            next = 1;
        }

        int output = decoderDim;
        for (int i = 0; i < decoderRates.Length; i++)
        {
            int input = decoderDim >> i;
            output = decoderDim >> (i + 1);
            int stride = decoderRates[i];
            string block = "decoder.model." + (next + i) + ".block.";

            AddAlpha(block + "0", input);

            // A transposed convolution's weight is [in, out, k], and weight_norm's dimension 0 is its INPUT.
            AddWeightNorm(block + "1", new long[] { input, output, 2 * stride }, input);
            Add(block + "1.bias", Uniform(-0.1, 0.1), output);

            AddConv(block + "2.linear", output, output, 1, false);

            for (int unit = 3; unit < 6; unit++)
            {
                string residual = block + unit + ".block.";
                AddAlpha(residual + "0", output);
                AddConv(residual + "1", output, depthwise ? 1 : output, 7, true);
                AddAlpha(residual + "2", output);
                AddConv(residual + "3", output, output, 1, true);
            }
        }

        // The last convolution is kept small, so that what reaches the tanh is mostly inside its linear range
        // and the comparison is of the arithmetic rather than of two outputs pinned at plus or minus one.
        int last = next + decoderRates.Length;
        AddAlpha("decoder.model." + last, output);
        AddConv("decoder.model." + (last + 1), 1, output, 7, true, 0.01, 0.03);
    }

    private void AddConv(string module, int outputs, int perGroupInputs, int kernel, bool bias,
        double smallest = 0.2, double largest = 0.6)
    {
        AddWeightNorm(module, new long[] { outputs, perGroupInputs, kernel }, outputs, smallest, largest);
        if (bias) Add(module + ".bias", Uniform(-0.1, 0.1), outputs);
    }

    private void AddWeightNorm(string module, long[] shape, int first, double smallest = 0.2, double largest = 0.6)
    {
        string magnitude = legacyNames ? ".weight_g" : ".parametrizations.weight.original0";
        string direction = legacyNames ? ".weight_v" : ".parametrizations.weight.original1";
        Add(module + magnitude, Uniform(smallest, largest), first, 1, 1);
        Add(module + direction, Uniform(-1, 1), shape);
    }

    private void AddAlpha(string module, int channels)
    {
        Add(module + ".alpha", Uniform(0.5, 1.5), 1, channels, 1);
    }

    private void Add(string name, Func<float> value, params long[] shape)
    {
        long count = 1;
        foreach (long dimension in shape) count *= dimension;
        float[] values = new float[count];
        for (long i = 0; i < count; i++) values[i] = value();
        Tensors.Add(name, new ReferenceTensor(shape, values));
    }

    private Func<float> Uniform(double low, double high) => () => (float)(low + (high - low) * Next());

    private double Next()
    {
        // SplitMix64: a few lines whose output is settled by the seed, here and on any machine.
        state += 0x9E3779B97F4A7C15UL;
        ulong z = state;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9UL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBUL;
        z ^= z >> 31;
        return (z >> 11) * (1.0 / 9007199254740992.0);
    }
}
