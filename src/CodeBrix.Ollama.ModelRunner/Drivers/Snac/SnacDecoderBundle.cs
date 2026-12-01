using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;

namespace CodeBrix.Ollama.ModelRunner;

/// <summary>
/// What an exported SNAC decoder bundle says about its graph, read out of the <c>snac_decoder.json</c> that
/// travels beside it, checked for consistency, and then held against the graph itself.
/// </summary>
/// <remarks>
/// <para>
/// THE CONTRACT (<c>codebrix.snac-decoder.v1</c>, written by CodeBrix.Ollama.ModelManager's managed SNAC
/// export). Every length is a whole multiple of <c>T0</c>, the length of the coarsest codes. One int64 input
/// per quantizer, <c>codes_q</c> of shape <c>[1, length_per_t0 * T0]</c>, holding codes from
/// <c>minimum</c> to <c>maximum</c>; one float input per noisy decoder block, <c>noise_k</c> of shape
/// <c>[1, 1, length_per_t0 * T0]</c>, holding draws of the standard normal distribution; one float output,
/// <c>audio</c>, of shape <c>[1, 1, length_per_t0 * T0]</c>, at <c>sampling_rate</c>. Nothing about the field
/// names is assumed beyond what that format declares.
/// </para>
/// <para>
/// A CODE OUTSIDE ITS RANGE IS REFUSED HERE, before the graph runs, because the graph would not refuse it:
/// ONNX's <c>Gather</c> reads a negative index from the far end of the codebook, so a code of -1 would
/// silently decode as the last entry.
/// </para>
/// </remarks>
internal sealed class SnacDecoderBundle
{
    /// <summary>The metadata file's name in the bundle.</summary>
    internal const string MetadataFileName = "snac_decoder.json";

    /// <summary>The only format this reader understands.</summary>
    internal const string Format = "codebrix.snac-decoder.v1";

    /// <summary>The only noise distribution it can fill an input with.</summary>
    internal const string NoiseDistribution = "standard_normal";

    private SnacDecoderBundle(
        string graphFileName,
        int samplingRate,
        int hopLength,
        int codebookSize,
        IReadOnlyList<SnacDecoderInput> codes,
        IReadOnlyList<SnacDecoderInput> noise,
        string audioOutputName,
        long audioPerT0)
    {
        GraphFileName = graphFileName;
        SamplingRate = samplingRate;
        HopLength = hopLength;
        CodebookSize = codebookSize;
        Codes = codes;
        Noise = noise;
        AudioOutputName = audioOutputName;
        AudioPerT0 = audioPerT0;
    }

    /// <summary>The bundle's name for the graph file.</summary>
    internal string GraphFileName { get; }

    /// <summary>The audio's sample frames per second.</summary>
    internal int SamplingRate { get; }

    /// <summary>The samples of audio per latent frame.</summary>
    internal int HopLength { get; }

    /// <summary>The entries in each quantizer's codebook.</summary>
    internal int CodebookSize { get; }

    /// <summary>The codes inputs, coarsest quantizer first.</summary>
    internal IReadOnlyList<SnacDecoderInput> Codes { get; }

    /// <summary>The noise inputs, first decoder block first; empty for a model without noise.</summary>
    internal IReadOnlyList<SnacDecoderInput> Noise { get; }

    /// <summary>The graph output's name.</summary>
    internal string AudioOutputName { get; }

    /// <summary>The samples of audio per coarsest code.</summary>
    internal long AudioPerT0 { get; }

    /// <summary>Reads the metadata out of a set of (logical file name to path) pairs.</summary>
    /// <param name="files">The bundle's files.</param>
    /// <param name="cancellationToken">A token to cancel the read.</param>
    /// <returns>The bundle.</returns>
    /// <exception cref="ModelLoadException">There is no metadata file among the files, or it is not one this reader understands.</exception>
    internal static async Task<SnacDecoderBundle> FromFilesAsync(
        IReadOnlyDictionary<string, string> files, CancellationToken cancellationToken)
    {
        if (!files.TryGetValue(MetadataFileName, out string path) || string.IsNullOrWhiteSpace(path))
        {
            throw new ModelLoadException(
                $"The SNAC decoder bundle's files do not include '{MetadataFileName}', which says what its graph "
                + "takes and gives. Export the codec with CodeBrix.Ollama.ModelManager's SnacDecoder route.");
        }

        return await FromFileAsync(path, cancellationToken).ConfigureAwait(false);
    }

    /// <summary>Reads the metadata out of a bundle directory.</summary>
    /// <param name="directory">The directory.</param>
    /// <param name="cancellationToken">A token to cancel the read.</param>
    /// <returns>The bundle.</returns>
    /// <exception cref="ModelLoadException">The directory holds no metadata file, or it is not one this reader understands.</exception>
    internal static Task<SnacDecoderBundle> FromDirectoryAsync(string directory, CancellationToken cancellationToken)
    {
        return FromFileAsync(Path.Combine(directory, MetadataFileName), cancellationToken);
    }

    private static async Task<SnacDecoderBundle> FromFileAsync(string path, CancellationToken cancellationToken)
    {
        if (!File.Exists(path))
        {
            throw new ModelLoadException($"There is no SNAC decoder metadata file at '{path}'.");
        }

        string json = await File.ReadAllTextAsync(path, cancellationToken).ConfigureAwait(false);
        return Parse(json, path);
    }

    /// <summary>Reads the metadata out of its text and checks that it is consistent.</summary>
    /// <param name="json">The file's text.</param>
    /// <param name="source">Where it came from, for messages.</param>
    /// <returns>The bundle.</returns>
    /// <exception cref="ModelLoadException">It is not JSON, not this format, or not consistent.</exception>
    internal static SnacDecoderBundle Parse(string json, string source)
    {
        JsonDocument document;
        try
        {
            document = JsonDocument.Parse(json);
        }
        catch (JsonException exception)
        {
            throw new ModelLoadException($"'{source}' is not JSON: {exception.Message}", exception);
        }

        using (document)
        {
            JsonElement root = document.RootElement;
            if (root.ValueKind != JsonValueKind.Object) throw Refuse(source, "it is not a JSON object");

            string format = ReadString(root, "format", source);
            if (!string.Equals(format, Format, StringComparison.Ordinal))
            {
                throw Refuse(source, $"its format is '{format}', and this library reads '{Format}'");
            }

            string graph = ReadString(root, "graph", source);
            int samplingRate = ReadPositiveInt(root, "sampling_rate", source);
            int hopLength = ReadPositiveInt(root, "hop_length", source);
            int codebookSize = ReadPositiveInt(root, "codebook_size", source);
            int latentPerT0 = ReadPositiveInt(root, "latent_per_t0", source);

            List<SnacDecoderInput> codes = new List<SnacDecoderInput>();
            List<SnacDecoderInput> noise = new List<SnacDecoderInput>();
            HashSet<string> names = new HashSet<string>(StringComparer.Ordinal);

            foreach (JsonElement input in ReadArray(root, "inputs", source))
            {
                SnacDecoderInput read = ReadInput(input, source, codebookSize);
                if (!names.Add(read.Name)) throw Refuse(source, $"it declares the input '{read.Name}' twice");
                (read.IsNoise ? noise : codes).Add(read);
            }

            codes.Sort((x, y) => x.Index.CompareTo(y.Index));
            noise.Sort((x, y) => x.Index.CompareTo(y.Index));

            if (codes.Count == 0) throw Refuse(source, "it declares no codes input");
            for (int i = 0; i < codes.Count; i++)
            {
                if (codes[i].Index != i)
                {
                    throw Refuse(source, "its codes inputs are not numbered from nought without a gap");
                }
            }

            for (int i = 1; i < noise.Count; i++)
            {
                if (noise[i].Index == noise[i - 1].Index)
                {
                    throw Refuse(source, $"two noise inputs belong to block {noise[i].Index}");
                }
            }

            List<JsonElement> outputs = ReadArray(root, "outputs", source);
            if (outputs.Count != 1) throw Refuse(source, $"it declares {outputs.Count} outputs, not one");

            JsonElement output = outputs[0];
            string outputName = ReadString(output, "name", source);
            string outputType = ReadString(output, "type", source);
            if (!string.Equals(outputType, "float32", StringComparison.Ordinal))
            {
                throw Refuse(source, $"its output '{outputName}' is {outputType}, not float32");
            }

            long audioPerT0 = ReadPositiveLong(output, "length_per_t0", source);
            if (audioPerT0 != (long)hopLength * latentPerT0)
            {
                throw Refuse(source, $"its output is {audioPerT0} samples per T0, which is not hop_length "
                    + $"({hopLength}) times latent_per_t0 ({latentPerT0})");
            }

            return new SnacDecoderBundle(graph, samplingRate, hopLength, codebookSize, codes, noise, outputName, audioPerT0);
        }
    }

    /// <summary>Holds the graph to what the metadata says it takes and gives.</summary>
    /// <param name="metadata">What the loaded graph declares.</param>
    /// <exception cref="ModelLoadException">An input or the output is missing, of another element type, or not described.</exception>
    internal void CheckGraph(OnnxModelMetadata metadata)
    {
        Dictionary<string, OnnxElementType> inputs = new Dictionary<string, OnnxElementType>(StringComparer.Ordinal);
        foreach (OnnxValueMetadata value in metadata.Inputs) inputs[value.Name] = value.ElementType;

        HashSet<string> described = new HashSet<string>(StringComparer.Ordinal);
        foreach (SnacDecoderInput input in AllInputs())
        {
            described.Add(input.Name);
            OnnxElementType expected = input.IsNoise ? OnnxElementType.Float : OnnxElementType.Int64;

            if (!inputs.TryGetValue(input.Name, out OnnxElementType actual))
            {
                throw new ModelLoadException(
                    $"The SNAC decoder graph '{GraphFileName}' has no input '{input.Name}', which its metadata describes.");
            }

            if (actual != expected)
            {
                throw new ModelLoadException(
                    $"The SNAC decoder graph's input '{input.Name}' is {actual}, and its metadata says {expected}.");
            }
        }

        foreach (string name in inputs.Keys)
        {
            if (!described.Contains(name))
            {
                throw new ModelLoadException(
                    $"The SNAC decoder graph takes an input '{name}' that its metadata does not describe.");
            }
        }

        foreach (OnnxValueMetadata value in metadata.Outputs)
        {
            if (!string.Equals(value.Name, AudioOutputName, StringComparison.Ordinal)) continue;
            if (value.ElementType == OnnxElementType.Float) return;

            throw new ModelLoadException(
                $"The SNAC decoder graph's output '{AudioOutputName}' is {value.ElementType}, not Float.");
        }

        throw new ModelLoadException(
            $"The SNAC decoder graph '{GraphFileName}' has no output '{AudioOutputName}', which its metadata describes.");
    }

    /// <summary>
    /// The coarsest codes' length <c>T0</c> for a set of codes, after checking every level's length and every
    /// code against the contract.
    /// </summary>
    /// <param name="codes">One array per quantizer, coarsest first.</param>
    /// <returns><c>T0</c>, at least one.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="codes"/> or one of its arrays is <see langword="null"/>.</exception>
    /// <exception cref="ArgumentException">There is the wrong number of levels, or a level is the wrong length.</exception>
    /// <exception cref="ArgumentOutOfRangeException">A code is outside its quantizer's range.</exception>
    internal long CheckCodes(IReadOnlyList<long[]> codes)
    {
        if (codes == null) throw new ArgumentNullException(nameof(codes));
        if (codes.Count != Codes.Count)
        {
            throw new ArgumentException(
                $"The SNAC decoder takes {Codes.Count} levels of codes, and {codes.Count} were given.", nameof(codes));
        }

        for (int q = 0; q < codes.Count; q++)
        {
            if (codes[q] == null) throw new ArgumentNullException(nameof(codes), $"Level {q} of the codes is null.");
        }

        long t0 = codes[0].Length / Codes[0].LengthPerT0;
        if (t0 < 1 || codes[0].Length % Codes[0].LengthPerT0 != 0)
        {
            throw new ArgumentException(
                $"The coarsest level holds {codes[0].Length} codes, which is not a positive whole number of "
                + $"{Codes[0].LengthPerT0}.", nameof(codes));
        }

        for (int q = 0; q < codes.Count; q++)
        {
            SnacDecoderInput input = Codes[q];
            if (codes[q].Length != t0 * input.LengthPerT0)
            {
                throw new ArgumentException(
                    $"Level {q} of the codes holds {codes[q].Length} codes; for {t0} coarse codes it must hold "
                    + $"{t0 * input.LengthPerT0}.", nameof(codes));
            }

            long[] level = codes[q];
            for (int i = 0; i < level.Length; i++)
            {
                if (level[i] < input.Minimum || level[i] > input.Maximum)
                {
                    throw new ArgumentOutOfRangeException(nameof(codes), level[i],
                        $"Code {i} of level {q} is outside the codebook's range {input.Minimum} to {input.Maximum}.");
                }
            }
        }

        return t0;
    }

    /// <summary>
    /// The graph's inputs for a set of codes: the codes themselves, and every noise input filled from the noise
    /// stream, block by block in ascending order, element by element in order.
    /// </summary>
    /// <param name="codes">One array per quantizer, coarsest first. Held, not copied.</param>
    /// <param name="noise">The noise stream.</param>
    /// <returns>The inputs by name, and <c>T0</c>.</returns>
    /// <exception cref="ArgumentException">The codes are not what <see cref="CheckCodes"/> accepts.</exception>
    internal (Dictionary<string, OnnxTensor> Inputs, long T0) BuildInputs(IReadOnlyList<long[]> codes, SpeechNoise noise)
    {
        if (noise == null) throw new ArgumentNullException(nameof(noise));

        long t0 = CheckCodes(codes);
        Dictionary<string, OnnxTensor> inputs = new Dictionary<string, OnnxTensor>(StringComparer.Ordinal);

        for (int q = 0; q < Codes.Count; q++)
        {
            inputs[Codes[q].Name] = OnnxTensor.FromInt64(codes[q], 1, codes[q].Length);
        }

        foreach (SnacDecoderInput input in Noise)
        {
            long length = checked(t0 * input.LengthPerT0);
            float[] values = new float[length];
            noise.Fill(values);
            inputs[input.Name] = OnnxTensor.FromFloats(values, 1, 1, length);
        }

        return (inputs, t0);
    }

    private IEnumerable<SnacDecoderInput> AllInputs()
    {
        foreach (SnacDecoderInput input in Codes) yield return input;
        foreach (SnacDecoderInput input in Noise) yield return input;
    }

    private static SnacDecoderInput ReadInput(JsonElement input, string source, int codebookSize)
    {
        if (input.ValueKind != JsonValueKind.Object) throw Refuse(source, "an entry of 'inputs' is not an object");

        string name = ReadString(input, "name", source);
        string type = ReadString(input, "type", source);
        long lengthPerT0 = ReadPositiveLong(input, "length_per_t0", source);

        if (input.TryGetProperty("quantizer", out JsonElement quantizer))
        {
            if (!string.Equals(type, "int64", StringComparison.Ordinal))
            {
                throw Refuse(source, $"its codes input '{name}' is {type}, not int64");
            }

            int index = ReadInt(quantizer, "quantizer", source);
            long minimum = ReadLong(input, "minimum", source);
            long maximum = ReadLong(input, "maximum", source);
            if (index < 0 || minimum < 0 || maximum < minimum || maximum >= codebookSize)
            {
                throw Refuse(source, $"its codes input '{name}' declares quantizer {index} with codes {minimum} to "
                    + $"{maximum}, which a codebook of {codebookSize} cannot hold");
            }

            return new SnacDecoderInput(name, false, index, lengthPerT0, minimum, maximum);
        }

        if (input.TryGetProperty("block", out JsonElement block))
        {
            if (!string.Equals(type, "float32", StringComparison.Ordinal))
            {
                throw Refuse(source, $"its noise input '{name}' is {type}, not float32");
            }

            string distribution = ReadString(input, "distribution", source);
            if (!string.Equals(distribution, NoiseDistribution, StringComparison.Ordinal))
            {
                throw Refuse(source, $"its noise input '{name}' draws from '{distribution}', and this library fills "
                    + $"noise from '{NoiseDistribution}' only");
            }

            int index = ReadInt(block, "block", source);
            if (index < 0) throw Refuse(source, $"its noise input '{name}' belongs to block {index}");

            return new SnacDecoderInput(name, true, index, lengthPerT0, 0, 0);
        }

        throw Refuse(source, $"its input '{name}' is neither a quantizer's codes nor a block's noise");
    }

    private static List<JsonElement> ReadArray(JsonElement parent, string name, string source)
    {
        if (!parent.TryGetProperty(name, out JsonElement value) || value.ValueKind != JsonValueKind.Array)
        {
            throw Refuse(source, $"it has no '{name}' array");
        }

        List<JsonElement> items = new List<JsonElement>();
        foreach (JsonElement item in value.EnumerateArray()) items.Add(item);
        return items;
    }

    private static string ReadString(JsonElement parent, string name, string source)
    {
        if (!parent.TryGetProperty(name, out JsonElement value) || value.ValueKind != JsonValueKind.String
            || string.IsNullOrWhiteSpace(value.GetString()))
        {
            throw Refuse(source, $"it has no '{name}' string");
        }

        return value.GetString();
    }

    private static long ReadLong(JsonElement parent, string name, string source)
    {
        if (!parent.TryGetProperty(name, out JsonElement value) || value.ValueKind != JsonValueKind.Number
            || !value.TryGetInt64(out long number))
        {
            throw Refuse(source, $"it has no whole-number '{name}'");
        }

        return number;
    }

    private static long ReadPositiveLong(JsonElement parent, string name, string source)
    {
        long value = ReadLong(parent, name, source);
        if (value < 1) throw Refuse(source, $"its '{name}' is {value.ToString(CultureInfo.InvariantCulture)}, not positive");
        return value;
    }

    private static int ReadPositiveInt(JsonElement parent, string name, string source)
    {
        long value = ReadPositiveLong(parent, name, source);
        if (value > int.MaxValue) throw Refuse(source, $"its '{name}' is too large");
        return (int)value;
    }

    private static int ReadInt(JsonElement value, string name, string source)
    {
        if (value.ValueKind != JsonValueKind.Number || !value.TryGetInt32(out int number))
        {
            throw Refuse(source, $"its '{name}' is not a whole number");
        }

        return number;
    }

    private static ModelLoadException Refuse(string source, string reason)
    {
        return new ModelLoadException($"The SNAC decoder metadata '{source}' cannot be used: {reason}.");
    }
}
