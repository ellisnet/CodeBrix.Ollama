using System;
using System.Collections.Generic;
using System.Globalization;
using System.Text.Json;

namespace CodeBrix.Ollama.ModelManager; //was previously: snac/snac.py@8f79a718;

/// <summary>
/// A SNAC checkpoint's <c>config.json</c>, read the way the publisher's <c>SNAC.from_config</c> reads it: every
/// key is a constructor argument, a key the file leaves out takes the constructor's default, and a key the
/// constructor does not take is refused - which is what <c>SNAC(**config)</c> does with it.
/// </summary>
/// <remarks>
/// <para>
/// Nothing here imports or runs anything of the publisher's. The file is read as data, its values are checked
/// against what this library's decoder export builds, and everything the decoder's shape depends on is worked
/// out from them: the latent width, the channels of every block, the hop length.
/// </para>
/// <para>
/// ONE THING IS NOT EXPORTED: a model whose <c>attn_window_size</c> is set has a local multi-head attention
/// layer in its decoder, which this export does not build. Such a model is refused with a
/// <see cref="NotSupportedException"/> rather than exported without it. The 24 kHz model sets it to
/// <see langword="null"/>; the publisher's 32 kHz and 44 kHz models set it.
/// </para>
/// </remarks>
internal sealed class SnacDecoderConfig
{
    /// <summary>The largest channel count, rate, codebook width or block count this reader accepts.</summary>
    internal const int MaximumDimension = 1 << 16;

    /// <summary>The largest codebook this reader accepts.</summary>
    internal const int MaximumCodebookSize = 1 << 24;

    /// <summary>The most rates or quantizer strides this reader accepts in one list.</summary>
    internal const int MaximumListLength = 16;

    /// <summary>The largest hop length, the product of the encoder's rates, this reader accepts.</summary>
    internal const int MaximumHopLength = 1 << 20;

    private static readonly string[] KnownKeys =
    {
        "sampling_rate", "encoder_dim", "encoder_rates", "latent_dim", "decoder_dim", "decoder_rates",
        "attn_window_size", "codebook_size", "codebook_dim", "vq_strides", "noise", "depthwise"
    };

    internal SnacDecoderConfig(int samplingRate, int encoderDim, IReadOnlyList<int> encoderRates, int? latentDim,
        int decoderDim, IReadOnlyList<int> decoderRates, int? attentionWindowSize, int codebookSize,
        int codebookDim, IReadOnlyList<int> vqStrides, bool noise, bool depthwise)
    {
        SamplingRate = RequireRange(samplingRate, 1, int.MaxValue, "sampling_rate");
        EncoderDim = RequireRange(encoderDim, 1, MaximumDimension, "encoder_dim");
        EncoderRates = RequireList(encoderRates, 1, MaximumDimension, "encoder_rates");
        DecoderDim = RequireRange(decoderDim, 1, MaximumDimension, "decoder_dim");
        DecoderRates = RequireList(decoderRates, 2, MaximumDimension, "decoder_rates");
        AttentionWindowSize = attentionWindowSize;
        CodebookSize = RequireRange(codebookSize, 1, MaximumCodebookSize, "codebook_size");
        CodebookDim = RequireRange(codebookDim, 1, MaximumDimension, "codebook_dim");
        VqStrides = RequireList(vqStrides, 1, MaximumDimension, "vq_strides");
        Noise = noise;
        Depthwise = depthwise;

        long encoderWidth = (long)EncoderDim << EncoderRates.Count;
        if (encoderWidth > MaximumDimension)
        {
            throw Invalid("encoder_dim doubled once for each of the " + EncoderRates.Count + " encoder rates is " +
                encoderWidth.ToString(CultureInfo.InvariantCulture) + ", more than " +
                MaximumDimension.ToString(CultureInfo.InvariantCulture));
        }

        LatentDim = latentDim.HasValue
            ? RequireRange(latentDim.Value, 1, MaximumDimension, "latent_dim")
            : (int)encoderWidth;

        if ((DecoderDim >> DecoderRates.Count) < 1)
        {
            throw Invalid("decoder_dim " + DecoderDim.ToString(CultureInfo.InvariantCulture) +
                " halved once for each of the " + DecoderRates.Count + " decoder rates leaves no channel for the " +
                "last block");
        }

        HopLength = Product(EncoderRates, "encoder_rates");
        UpsamplingFactor = Product(DecoderRates, "decoder_rates");
        if (HopLength != UpsamplingFactor)
        {
            throw Invalid("the encoder's rates multiply to " + HopLength.ToString(CultureInfo.InvariantCulture) +
                " and the decoder's to " + UpsamplingFactor.ToString(CultureInfo.InvariantCulture) +
                ", so the decoder would not write one hop of audio for each latent frame");
        }

        for (int i = 0; i < VqStrides.Count; i++)
        {
            if (VqStrides[0] % VqStrides[i] != 0)
            {
                throw Invalid("vq_strides[" + i + "] is " + VqStrides[i].ToString(CultureInfo.InvariantCulture) +
                    ", which does not divide the first stride, " + VqStrides[0].ToString(CultureInfo.InvariantCulture) +
                    ", so its codes cannot be a whole multiple of the coarsest quantizer's");
            }
        }
    }

    /// <summary>The sample rate of the audio the model writes, in hertz.</summary>
    internal int SamplingRate { get; }

    /// <summary>The encoder's first width.</summary>
    internal int EncoderDim { get; }

    /// <summary>The encoder's downsampling rates, in order.</summary>
    internal IReadOnlyList<int> EncoderRates { get; }

    /// <summary>The latent width: <c>latent_dim</c>, or <c>encoder_dim * 2^len(encoder_rates)</c> when that is null.</summary>
    internal int LatentDim { get; }

    /// <summary>The decoder's first width.</summary>
    internal int DecoderDim { get; }

    /// <summary>The decoder's upsampling rates, in order.</summary>
    internal IReadOnlyList<int> DecoderRates { get; }

    /// <summary>The local attention window, or <see langword="null"/> for a model with no attention.</summary>
    internal int? AttentionWindowSize { get; }

    /// <summary>The number of entries in each codebook.</summary>
    internal int CodebookSize { get; }

    /// <summary>The width of one codebook entry.</summary>
    internal int CodebookDim { get; }

    /// <summary>How many latent frames one code of each quantizer covers, coarsest first.</summary>
    internal IReadOnlyList<int> VqStrides { get; }

    /// <summary>Whether each decoder block adds noise after its transposed convolution.</summary>
    internal bool Noise { get; }

    /// <summary>Whether the decoder's first convolution and its residual units are depthwise.</summary>
    internal bool Depthwise { get; }

    /// <summary>The samples one latent frame stands for: the product of the encoder's rates.</summary>
    internal int HopLength { get; }

    /// <summary>How many times longer the decoder makes the time axis: the product of the decoder's rates.</summary>
    internal int UpsamplingFactor { get; }

    /// <summary>
    /// Reads a <c>config.json</c>.
    /// </summary>
    /// <param name="json">The text of the file.</param>
    /// <param name="source">Where the file came from, for the message.</param>
    /// <returns>The configuration.</returns>
    /// <exception cref="CheckpointFormatException">
    /// The file is not a JSON object, names a key the publisher's constructor does not take, repeats a key, or
    /// holds a value of the wrong kind or outside what a SNAC model declares.
    /// </exception>
    /// <exception cref="NotSupportedException">The model has a local attention layer, which is not exported.</exception>
    internal static SnacDecoderConfig Parse(string json, string source)
    {
        if (string.IsNullOrWhiteSpace(json))
        {
            throw new CheckpointFormatException("The SNAC configuration " + source + " is empty or missing.");
        }

        JsonDocument document;
        try
        {
            document = JsonDocument.Parse(json);
        }
        catch (JsonException exception)
        {
            throw new CheckpointFormatException(
                "The SNAC configuration " + source + " is not valid JSON: " + exception.Message, exception);
        }

        using (document)
        {
            JsonElement root = document.RootElement;
            if (root.ValueKind != JsonValueKind.Object)
            {
                throw new CheckpointFormatException("The SNAC configuration " + source + " is not a JSON object.");
            }

            var values = new Dictionary<string, JsonElement>(StringComparer.Ordinal);
            foreach (JsonProperty property in root.EnumerateObject())
            {
                if (Array.IndexOf(KnownKeys, property.Name) < 0)
                {
                    throw new CheckpointFormatException("The SNAC configuration " + source + " names \"" +
                        property.Name + "\", which is not an argument of the SNAC constructor, so it is not a " +
                        "SNAC configuration this export reads.");
                }

                if (!values.TryAdd(property.Name, property.Value))
                {
                    throw new CheckpointFormatException("The SNAC configuration " + source + " names \"" +
                        property.Name + "\" more than once.");
                }
            }

            try
            {
                int? window = ReadNullableInt(values, "attn_window_size", 32);
                if (window.HasValue)
                {
                    throw new NotSupportedException("The SNAC model " + source + " sets attn_window_size to " +
                        window.Value.ToString(CultureInfo.InvariantCulture) + ", which gives its decoder a local " +
                        "multi-head attention layer. The SnacDecoder export builds decoders without one - the " +
                        "publisher's 24 kHz model - and refuses this one rather than leave the layer out.");
                }

                return new SnacDecoderConfig(
                    ReadInt(values, "sampling_rate", 44100),
                    ReadInt(values, "encoder_dim", 64),
                    ReadIntList(values, "encoder_rates", new[] { 3, 3, 7, 7 }),
                    ReadNullableInt(values, "latent_dim", null),
                    ReadInt(values, "decoder_dim", 1536),
                    ReadIntList(values, "decoder_rates", new[] { 7, 7, 3, 3 }),
                    window,
                    ReadInt(values, "codebook_size", 4096),
                    ReadInt(values, "codebook_dim", 8),
                    ReadIntList(values, "vq_strides", new[] { 8, 4, 2, 1 }),
                    ReadBool(values, "noise", true),
                    ReadBool(values, "depthwise", true));
            }
            catch (CheckpointFormatException exception)
            {
                throw new CheckpointFormatException(
                    "The SNAC configuration " + source + " cannot be exported: " + exception.Message, exception);
            }
        }
    }

    private static int ReadInt(Dictionary<string, JsonElement> values, string key, int fallback)
    {
        if (!values.TryGetValue(key, out JsonElement value))
        {
            return fallback;
        }

        if (value.ValueKind != JsonValueKind.Number || !value.TryGetInt32(out int number))
        {
            throw Invalid(key + " is not a whole number");
        }

        return number;
    }

    private static int? ReadNullableInt(Dictionary<string, JsonElement> values, string key, int? fallback)
    {
        if (!values.TryGetValue(key, out JsonElement value))
        {
            return fallback;
        }

        if (value.ValueKind == JsonValueKind.Null)
        {
            return null;
        }

        if (value.ValueKind != JsonValueKind.Number || !value.TryGetInt32(out int number))
        {
            throw Invalid(key + " is neither null nor a whole number");
        }

        return number;
    }

    private static bool ReadBool(Dictionary<string, JsonElement> values, string key, bool fallback)
    {
        if (!values.TryGetValue(key, out JsonElement value))
        {
            return fallback;
        }

        if (value.ValueKind == JsonValueKind.True)
        {
            return true;
        }

        if (value.ValueKind == JsonValueKind.False)
        {
            return false;
        }

        throw Invalid(key + " is not true or false");
    }

    private static int[] ReadIntList(Dictionary<string, JsonElement> values, string key, int[] fallback)
    {
        if (!values.TryGetValue(key, out JsonElement value))
        {
            return fallback;
        }

        if (value.ValueKind != JsonValueKind.Array)
        {
            throw Invalid(key + " is not a list");
        }

        int count = value.GetArrayLength();
        if (count > MaximumListLength)
        {
            throw Invalid(key + " has " + count + " entries, more than " + MaximumListLength);
        }

        var result = new int[count];
        int i = 0;
        foreach (JsonElement item in value.EnumerateArray())
        {
            if (item.ValueKind != JsonValueKind.Number || !item.TryGetInt32(out int number))
            {
                throw Invalid(key + "[" + i + "] is not a whole number");
            }

            result[i++] = number;
        }

        return result;
    }

    private static int RequireRange(int value, int minimum, int maximum, string key)
    {
        if (value < minimum || value > maximum)
        {
            throw Invalid(key + " is " + value.ToString(CultureInfo.InvariantCulture) + ", outside " +
                minimum.ToString(CultureInfo.InvariantCulture) + " to " +
                maximum.ToString(CultureInfo.InvariantCulture));
        }

        return value;
    }

    private static IReadOnlyList<int> RequireList(IReadOnlyList<int> values, int minimum, int maximum, string key)
    {
        if (values == null || values.Count == 0)
        {
            throw Invalid(key + " is empty");
        }

        if (values.Count > MaximumListLength)
        {
            throw Invalid(key + " has " + values.Count + " entries, more than " + MaximumListLength);
        }

        var copy = new int[values.Count];
        for (int i = 0; i < copy.Length; i++)
        {
            copy[i] = RequireRange(values[i], minimum, maximum, key + "[" + i + "]");
        }

        return copy;
    }

    private static int Product(IReadOnlyList<int> values, string key)
    {
        long product = 1;
        foreach (int value in values)
        {
            product *= value;
            if (product > MaximumHopLength)
            {
                throw Invalid("the entries of " + key + " multiply to more than " +
                    MaximumHopLength.ToString(CultureInfo.InvariantCulture));
            }
        }

        return (int)product;
    }

    private static CheckpointFormatException Invalid(string problem)
    {
        return new CheckpointFormatException(problem + ".");
    }
}
