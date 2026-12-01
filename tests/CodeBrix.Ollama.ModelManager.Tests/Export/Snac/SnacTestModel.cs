using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.IO.Compression;
using System.Text;
using System.Text.Json;

namespace CodeBrix.Ollama.ModelManager.Tests;

/// <summary>
/// Synthetic SNAC models for the export tests: a configuration small enough to build in a moment, the tensor
/// inventory a checkpoint of it holds under either weight-norm naming, deterministic values for every tensor,
/// and writers for the two containers the route reads - a safetensors file and a PyTorch zip pickle with the
/// <c>_metadata</c> attribute <c>torch.save</c> writes.
/// </summary>
/// <remarks>
/// The names a checkpoint holds are derived from the same layout the export reads, so they prove the plan's
/// bookkeeping rather than the layout itself; the layout is held to the publisher's real names by the spot
/// checks in <see cref="SnacDecoderLayoutTests"/> and by the gated live test against the published file.
/// </remarks>
internal static class SnacTestModel
{
    /// <summary>The publisher's 24 kHz configuration, as hubertsiuzdak/snac_24khz ships it.</summary>
    internal const string Snac24kHzConfigJson =
        "{\"sampling_rate\": 24000, \"encoder_dim\": 48, \"encoder_rates\": [2, 4, 8, 8], \"decoder_dim\": 1024, " +
        "\"decoder_rates\": [8, 8, 4, 2], \"attn_window_size\": null, \"codebook_size\": 4096, \"codebook_dim\": 8, " +
        "\"vq_strides\": [4, 2, 1], \"noise\": true, \"depthwise\": true}";

    /// <summary>A tiny configuration of the same shape: two quantizers, two decoder blocks, eight channels.</summary>
    internal const string TinyConfigJson =
        "{\"sampling_rate\": 16, \"encoder_dim\": 2, \"encoder_rates\": [2, 2], \"decoder_dim\": 8, " +
        "\"decoder_rates\": [2, 2], \"attn_window_size\": null, \"codebook_size\": 5, \"codebook_dim\": 2, " +
        "\"vq_strides\": [2, 1], \"noise\": true, \"depthwise\": true}";

    /// <summary>The 24 kHz layout.</summary>
    internal static SnacDecoderLayout Snac24kHz()
        => new SnacDecoderLayout(SnacDecoderConfig.Parse(Snac24kHzConfigJson, "snac_24khz/config.json"));

    /// <summary>The tiny layout.</summary>
    internal static SnacDecoderLayout Tiny()
        => new SnacDecoderLayout(SnacDecoderConfig.Parse(TinyConfigJson, "tiny/config.json"));

    /// <summary>
    /// The tensors a checkpoint of <paramref name="layout"/> holds, in the order the publisher's state dictionary
    /// lists them: the encoder, then the quantizers, then the decoder.
    /// </summary>
    /// <param name="layout">The model.</param>
    /// <param name="legacy">Name the weight-normalized layers <c>weight_g</c>/<c>weight_v</c> rather than
    /// <c>parametrizations.weight.original0/1</c>.</param>
    /// <param name="includeSkipped">Include the encoder and every <c>in_proj</c>.</param>
    /// <returns>The names and shapes.</returns>
    internal static List<KeyValuePair<string, long[]>> CheckpointInventory(SnacDecoderLayout layout, bool legacy,
        bool includeSkipped = true)
    {
        var inventory = new List<KeyValuePair<string, long[]>>();
        if (includeSkipped)
        {
            foreach (SnacConvLayout conv in layout.EncoderConvs)
            {
                AddConv(inventory, conv, legacy);
            }

            foreach (SnacSnakeLayout snake in layout.EncoderSnakes)
            {
                inventory.Add(Entry(snake.AlphaName, snake.AlphaShape));
            }
        }

        foreach (SnacQuantizerLayout quantizer in layout.Quantizers)
        {
            if (includeSkipped)
            {
                AddConv(inventory, quantizer.InProjection, legacy);
            }

            AddConv(inventory, quantizer.OutProjection, legacy);
            inventory.Add(Entry(quantizer.CodebookName, quantizer.CodebookShape));
        }

        foreach (SnacConvLayout conv in layout.DecodeConvs)
        {
            if (!conv.Module.StartsWith("quantizer.", StringComparison.Ordinal))
            {
                AddConv(inventory, conv, legacy);
            }
        }

        foreach (SnacSnakeLayout snake in layout.DecodeSnakes)
        {
            inventory.Add(Entry(snake.AlphaName, snake.AlphaShape));
        }

        return inventory;
    }

    /// <summary>Descriptors for an inventory, as a checkpoint reader would list them.</summary>
    internal static List<CheckpointTensor> Descriptors(IEnumerable<KeyValuePair<string, long[]>> inventory,
        CheckpointDataType dataType = CheckpointDataType.F32)
    {
        var tensors = new List<CheckpointTensor>();
        foreach (KeyValuePair<string, long[]> entry in inventory)
        {
            tensors.Add(new CheckpointTensor(entry.Key, dataType, entry.Value, 0));
        }

        return tensors;
    }

    /// <summary>
    /// Deterministic values for one tensor: a smooth function of its name and position, never nought, and
    /// positive for an <c>alpha</c> so that the activation's reciprocal is well away from its epsilon.
    /// </summary>
    internal static float[] Values(string name, long count)
    {
        double phase = 0;
        foreach (char character in name)
        {
            phase = (phase * 31 + character) % 1000;
        }

        var values = new float[count];
        bool positive = name.EndsWith(".alpha", StringComparison.Ordinal)
            || name.EndsWith("original0", StringComparison.Ordinal)
            || name.EndsWith("weight_g", StringComparison.Ordinal);
        for (long i = 0; i < count; i++)
        {
            double value = Math.Sin(phase + (i * 0.731)) * 0.5;
            if (positive)
            {
                value = 0.5 + Math.Abs(value);
            }
            else if (Math.Abs(value) < 0.01)
            {
                value = 0.01;
            }

            values[i] = (float)value;
        }

        return values;
    }

    /// <summary>A plain decoder state dictionary of <paramref name="layout"/>, with deterministic values.</summary>
    internal static Dictionary<string, SnacTensor> PlainState(SnacDecoderLayout layout)
    {
        var state = new Dictionary<string, SnacTensor>(StringComparer.Ordinal);
        foreach (SnacQuantizerLayout quantizer in layout.Quantizers)
        {
            Add(state, quantizer.CodebookName, quantizer.CodebookShape);
        }

        foreach (SnacConvLayout conv in layout.DecodeConvs)
        {
            Add(state, conv.WeightName, conv.WeightShape);
            if (conv.HasBias)
            {
                Add(state, conv.BiasName, new long[] { conv.OutChannels });
            }
        }

        foreach (SnacSnakeLayout snake in layout.DecodeSnakes)
        {
            Add(state, snake.AlphaName, snake.AlphaShape);
        }

        return state;
    }

    /// <summary>Writes a safetensors file holding an inventory, with <see cref="Values"/> for every tensor.</summary>
    internal static void WriteSafetensors(string path, IReadOnlyList<KeyValuePair<string, long[]>> inventory)
    {
        using var data = new MemoryStream();
        using var header = new MemoryStream();
        using (var json = new Utf8JsonWriter(header))
        {
            json.WriteStartObject();
            foreach (KeyValuePair<string, long[]> entry in inventory)
            {
                long start = data.Length;
                WriteFloats(data, Values(entry.Key, Count(entry.Value)));
                json.WriteStartObject(entry.Key);
                json.WriteString("dtype", "F32");
                json.WriteStartArray("shape");
                foreach (long dimension in entry.Value)
                {
                    json.WriteNumberValue(dimension);
                }

                json.WriteEndArray();
                json.WriteStartArray("data_offsets");
                json.WriteNumberValue(start);
                json.WriteNumberValue(data.Length);
                json.WriteEndArray();
                json.WriteEndObject();
            }

            json.WriteEndObject();
        }

        using var file = new FileStream(path, FileMode.Create, FileAccess.Write);
        file.Write(BitConverter.GetBytes((ulong)header.Length));
        header.WriteTo(file);
        data.WriteTo(file);
    }

    /// <summary>
    /// Writes a PyTorch zip checkpoint holding an inventory, the way <c>torch.save(model.state_dict())</c> lays it
    /// out: a protocol 2 pickle of an ordered dictionary of rebuilt tensors, one storage per tensor, and - when
    /// <paramref name="withMetadata"/> is set - the <c>_metadata</c> attribute applied with BUILD at the end.
    /// </summary>
    internal static void WritePyTorchZip(string path, IReadOnlyList<KeyValuePair<string, long[]>> inventory,
        bool withMetadata)
    {
        var pickle = new PickleWriter();
        pickle.Protocol();
        pickle.Global("collections", "OrderedDict").EmptyTuple().Reduce();
        pickle.Mark();
        for (int i = 0; i < inventory.Count; i++)
        {
            long[] shape = inventory[i].Value;
            long count = Count(shape);
            pickle.Unicode(inventory[i].Key);
            pickle.Global("torch._utils", "_rebuild_tensor_v2");
            pickle.Mark();
            pickle.Mark().Unicode("storage").Global("torch", "FloatStorage")
                .Unicode(i.ToString(CultureInfo.InvariantCulture)).Unicode("cpu").Int(count).Tuple().PersistentId();
            pickle.Int(0);
            pickle.Mark();
            foreach (long dimension in shape)
            {
                pickle.Int(dimension);
            }

            pickle.Tuple();
            pickle.Mark();
            long stride = 1;
            var strides = new long[shape.Length];
            for (int d = shape.Length - 1; d >= 0; d--)
            {
                strides[d] = stride;
                stride *= shape[d];
            }

            foreach (long value in strides)
            {
                pickle.Int(value);
            }

            pickle.Tuple();
            pickle.False();
            pickle.Global("collections", "OrderedDict").EmptyTuple().Reduce();
            pickle.Tuple().Reduce();
        }

        pickle.SetItems();
        if (withMetadata)
        {
            pickle.EmptyDict().Unicode("_metadata").Global("collections", "OrderedDict").EmptyTuple().Reduce();
            pickle.Mark();
            pickle.Unicode(string.Empty).EmptyDict().Unicode("version").Int(1).SetItem();
            pickle.Unicode("decoder").EmptyDict().Unicode("version").Int(1).SetItem();
            pickle.SetItems();
            pickle.SetItem();
            pickle.Build();
        }

        byte[] bytes = pickle.Stop();
        using var archive = ZipFile.Open(path, ZipArchiveMode.Create);
        Store(archive, "archive/data.pkl", bytes);
        Store(archive, "archive/byteorder", Encoding.ASCII.GetBytes("little"));
        for (int i = 0; i < inventory.Count; i++)
        {
            using var data = new MemoryStream();
            WriteFloats(data, Values(inventory[i].Key, Count(inventory[i].Value)));
            Store(archive, "archive/data/" + i.ToString(CultureInfo.InvariantCulture), data.ToArray());
        }

        Store(archive, "archive/version", Encoding.ASCII.GetBytes("3\n"));
    }

    /// <summary>The number of values a shape holds.</summary>
    internal static long Count(IReadOnlyList<long> shape)
    {
        long count = 1;
        foreach (long dimension in shape)
        {
            count *= dimension;
        }

        return count;
    }

    private static void Add(Dictionary<string, SnacTensor> state, string name, IReadOnlyList<long> shape)
    {
        state.Add(name, new SnacTensor(name, shape, Values(name, Count(shape))));
    }

    private static void AddConv(List<KeyValuePair<string, long[]>> inventory, SnacConvLayout conv, bool legacy)
    {
        if (conv.HasBias)
        {
            inventory.Add(Entry(conv.BiasName, new long[] { conv.OutChannels }));
        }

        inventory.Add(Entry(conv.Module + (legacy ? ".weight_g" : ".parametrizations.weight.original0"),
            conv.MagnitudeShape));
        inventory.Add(Entry(conv.Module + (legacy ? ".weight_v" : ".parametrizations.weight.original1"),
            conv.WeightShape));
    }

    private static KeyValuePair<string, long[]> Entry(string name, IReadOnlyList<long> shape)
    {
        var copy = new long[shape.Count];
        for (int i = 0; i < copy.Length; i++)
        {
            copy[i] = shape[i];
        }

        return new KeyValuePair<string, long[]>(name, copy);
    }

    private static void WriteFloats(Stream stream, float[] values)
    {
        var buffer = new byte[values.Length * sizeof(float)];
        Buffer.BlockCopy(values, 0, buffer, 0, buffer.Length);
        stream.Write(buffer, 0, buffer.Length);
    }

    private static void Store(ZipArchive archive, string name, byte[] bytes)
    {
        ZipArchiveEntry entry = archive.CreateEntry(name, CompressionLevel.NoCompression);
        using Stream stream = entry.Open();
        stream.Write(bytes, 0, bytes.Length);
    }

    /// <summary>The protocol 2 opcodes a state dictionary is written with, and nothing else.</summary>
    private sealed class PickleWriter
    {
        private readonly MemoryStream _stream = new MemoryStream();

        internal PickleWriter Protocol()
        {
            _stream.WriteByte(0x80);
            _stream.WriteByte(2);
            return this;
        }

        internal PickleWriter Mark() => Opcode((byte)'(');

        internal PickleWriter Tuple() => Opcode((byte)'t');

        internal PickleWriter EmptyTuple() => Opcode((byte)')');

        internal PickleWriter EmptyDict() => Opcode((byte)'}');

        internal PickleWriter Reduce() => Opcode((byte)'R');

        internal PickleWriter PersistentId() => Opcode((byte)'Q');

        internal PickleWriter SetItem() => Opcode((byte)'s');

        internal PickleWriter SetItems() => Opcode((byte)'u');

        internal PickleWriter Build() => Opcode((byte)'b');

        internal PickleWriter False() => Opcode(0x89);

        internal PickleWriter Unicode(string value)
        {
            byte[] bytes = Encoding.UTF8.GetBytes(value);
            _stream.WriteByte((byte)'X');
            _stream.Write(BitConverter.GetBytes(bytes.Length), 0, 4);
            _stream.Write(bytes, 0, bytes.Length);
            return this;
        }

        internal PickleWriter Int(long value)
        {
            _stream.WriteByte((byte)'J');
            _stream.Write(BitConverter.GetBytes(checked((int)value)), 0, 4);
            return this;
        }

        internal PickleWriter Global(string module, string name)
        {
            _stream.WriteByte((byte)'c');
            byte[] bytes = Encoding.UTF8.GetBytes(module + "\n" + name + "\n");
            _stream.Write(bytes, 0, bytes.Length);
            return this;
        }

        internal byte[] Stop()
        {
            _stream.WriteByte((byte)'.');
            return _stream.ToArray();
        }

        private PickleWriter Opcode(byte opcode)
        {
            _stream.WriteByte(opcode);
            return this;
        }
    }
}
