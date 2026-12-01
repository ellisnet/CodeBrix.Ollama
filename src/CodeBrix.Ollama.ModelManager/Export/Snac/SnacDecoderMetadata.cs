using System;
using System.Collections.Generic;
using System.IO;
using System.Text;
using System.Text.Json;

namespace CodeBrix.Ollama.ModelManager;

/// <summary>
/// Writes <c>snac_decoder.json</c>, the small file that travels beside the decoder graph and says what a runner
/// needs to know without opening it: the audio's sample rate and hop length, the quantizers' strides and
/// codebook size, every input's and the output's name, element type and dimensions, the length of each noise
/// input as a multiple of the latent length, and where the weights came from.
/// </summary>
/// <remarks>
/// <para>
/// THE LENGTHS. Every length in the graph is a whole multiple of <c>T0</c>, the length of the coarsest codes
/// (<c>codes_0</c>), and the graph's symbolic dimensions are spelled that way - <c>T0</c>, <c>2*T0</c>,
/// <c>4*T0</c>. The latent length <c>N</c> is <c>latent_per_t0 * T0</c> - for the 24 kHz model, <c>4 * T0</c>,
/// the length of the finest codes - and each noise input is <c>noise_length_per_n[k] * N</c> long: the length
/// right after block <c>k</c>'s transposed convolution. The audio is <c>hop_length * N</c> samples.
/// </para>
/// <para>
/// The keys are spelled the way SNAC's own <c>config.json</c> spells them. The file is deterministic: the same
/// model and the same source always write the same bytes.
/// </para>
/// </remarks>
internal static class SnacDecoderMetadata
{
    /// <summary>The format the file declares, which a reader checks before it reads anything else.</summary>
    internal const string Format = "codebrix.snac-decoder.v1";

    /// <summary>What a noise input holds: one draw of the standard normal distribution per element.</summary>
    internal const string NoiseDistribution = "standard_normal";

    /// <summary>
    /// Writes the file's text.
    /// </summary>
    /// <param name="layout">The model's layout.</param>
    /// <param name="plan">The plan the weights were read by.</param>
    /// <param name="graphFileName">The graph's file name beside this one.</param>
    /// <param name="source">Where the weights came from.</param>
    /// <returns>The JSON text, indented, ending in a newline.</returns>
    internal static string Write(SnacDecoderLayout layout, SnacCheckpointPlan plan, string graphFileName,
        SnacExportSource source)
    {
        if (layout == null)
        {
            throw new ArgumentNullException(nameof(layout));
        }

        if (plan == null)
        {
            throw new ArgumentNullException(nameof(plan));
        }

        if (source == null)
        {
            throw new ArgumentNullException(nameof(source));
        }

        SnacDecoderConfig config = layout.Config;
        long coarsest = layout.LatentPerCoarsest;
        using var buffer = new MemoryStream();
        using (var json = new Utf8JsonWriter(buffer, new JsonWriterOptions { Indented = true }))
        {
            json.WriteStartObject();
            json.WriteString("format", Format);
            json.WriteString("kind", "snac-decoder");
            json.WriteString("graph", graphFileName);
            json.WriteNumber("opset", SnacDecoderGraphBuilder.OpsetVersion);
            json.WriteNumber("sampling_rate", config.SamplingRate);
            json.WriteNumber("hop_length", config.HopLength);
            json.WriteNumber("latent_dim", config.LatentDim);
            json.WriteNumber("codebook_size", config.CodebookSize);
            json.WriteNumber("codebook_dim", config.CodebookDim);
            WriteNumbers(json, "vq_strides", config.VqStrides);
            json.WriteNumber("decoder_dim", config.DecoderDim);
            WriteNumbers(json, "decoder_rates", config.DecoderRates);
            json.WriteBoolean("noise", config.Noise);
            json.WriteBoolean("depthwise", config.Depthwise);
            json.WriteString("length_symbol", SnacDecoderLayout.CoarsestLengthName);
            json.WriteNumber("latent_per_t0", coarsest);

            var noiseLengths = new List<long>();
            json.WriteStartArray("inputs");
            foreach (SnacQuantizerLayout quantizer in layout.Quantizers)
            {
                json.WriteStartObject();
                json.WriteString("name", quantizer.CodesInputName);
                json.WriteString("type", "int64");
                WriteDimensions(json, quantizer.LengthPerCoarsest, 1);
                json.WriteNumber("length_per_t0", quantizer.LengthPerCoarsest);
                json.WriteNumber("quantizer", quantizer.Index);
                json.WriteNumber("stride", quantizer.Stride);
                json.WriteNumber("minimum", 0);
                json.WriteNumber("maximum", quantizer.CodebookSize - 1);
                json.WriteEndObject();
            }

            foreach (SnacDecoderBlockLayout block in layout.Blocks)
            {
                if (block.NoiseProjection == null)
                {
                    continue;
                }

                noiseLengths.Add(block.LengthPerLatent);
                json.WriteStartObject();
                json.WriteString("name", block.NoiseInputName);
                json.WriteString("type", "float32");
                WriteDimensions(json, block.LengthPerLatent * coarsest, 1, 1);
                json.WriteNumber("length_per_t0", block.LengthPerLatent * coarsest);
                json.WriteNumber("length_per_n", block.LengthPerLatent);
                json.WriteNumber("block", block.Index);
                json.WriteString("distribution", NoiseDistribution);
                json.WriteEndObject();
            }

            json.WriteEndArray();

            json.WriteStartArray("outputs");
            json.WriteStartObject();
            json.WriteString("name", SnacDecoderLayout.AudioOutputName);
            json.WriteString("type", "float32");
            WriteDimensions(json, layout.AudioPerLatent * coarsest, 1, 1);
            json.WriteNumber("length_per_t0", layout.AudioPerLatent * coarsest);
            json.WriteNumber("length_per_n", layout.AudioPerLatent);
            json.WriteEndObject();
            json.WriteEndArray();

            WriteNumbers(json, "noise_length_per_n", noiseLengths);

            json.WriteStartObject("source");
            WriteNullableString(json, "model", source.Model);
            WriteNullableString(json, "repository", source.Repository);
            WriteNullableString(json, "revision", source.Revision);
            WriteNullableString(json, "checkpoint", source.CheckpointFile);
            WriteNullableString(json, "weight_norm", plan.WeightNormNaming);
            json.WriteNumber("tensors_read", plan.Consumed.Count);
            json.WriteNumber("tensors_skipped", plan.Skipped.Count);
            json.WriteEndObject();

            json.WriteStartObject("reference");
            json.WriteString("repository", SnacDecoderExport.ReferenceRepository);
            json.WriteString("commit", SnacDecoderExport.ReferenceCommit);
            json.WriteEndObject();

            json.WriteEndObject();
        }

        return Encoding.UTF8.GetString(buffer.ToArray()) + "\n";
    }

    private static void WriteDimensions(Utf8JsonWriter json, long lengthPerCoarsest, params long[] leading)
    {
        json.WriteStartArray("dims");
        foreach (long dimension in leading)
        {
            json.WriteNumberValue(dimension);
        }

        json.WriteStringValue(SnacDecoderLayout.LengthName(lengthPerCoarsest));
        json.WriteEndArray();
    }

    private static void WriteNumbers(Utf8JsonWriter json, string name, IReadOnlyList<int> values)
    {
        json.WriteStartArray(name);
        foreach (int value in values)
        {
            json.WriteNumberValue(value);
        }

        json.WriteEndArray();
    }

    private static void WriteNumbers(Utf8JsonWriter json, string name, IReadOnlyList<long> values)
    {
        json.WriteStartArray(name);
        foreach (long value in values)
        {
            json.WriteNumberValue(value);
        }

        json.WriteEndArray();
    }

    private static void WriteNullableString(Utf8JsonWriter json, string name, string value)
    {
        if (value == null)
        {
            json.WriteNull(name);
        }
        else
        {
            json.WriteString(name, value);
        }
    }
}
