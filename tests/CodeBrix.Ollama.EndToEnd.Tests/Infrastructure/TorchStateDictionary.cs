using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Text;

namespace CodeBrix.Ollama.EndToEnd.Tests;

/// <summary>
/// A test-side reader for the one kind of PyTorch checkpoint the SNAC reference needs: a zip written by
/// <c>torch.save(model.state_dict())</c>, holding single-precision tensors. It reads the pickle as data - a
/// small stack machine that knows the opcodes such a file uses and builds nothing but dictionaries, tuples and
/// tensor descriptions - and refuses anything else.
/// </summary>
/// <remarks>
/// It is deliberately NOT CodeBrix.Ollama.ModelManager's restricted reader, which is internal to that
/// library and is the very thing whose export this project checks: the reference weights must come in by a
/// road of their own. It understands exactly three globals - <c>collections.OrderedDict</c>,
/// <c>torch._utils._rebuild_tensor_v2</c> and <c>torch.FloatStorage</c> - and only a contiguous tensor.
/// </remarks>
public static class TorchStateDictionary
{
    /// <summary>Reads every tensor of a state dictionary.</summary>
    /// <param name="path">The <c>pytorch_model.bin</c> (a zip).</param>
    /// <returns>The tensors by name.</returns>
    /// <exception cref="InvalidDataException">The file is not a checkpoint of the kind this reads.</exception>
    public static Dictionary<string, ReferenceTensor> Read(string path)
    {
        using ZipArchive archive = ZipFile.OpenRead(path);
        ZipArchiveEntry pickle = archive.Entries.FirstOrDefault(e => e.FullName.EndsWith("/data.pkl", StringComparison.Ordinal))
            ?? throw new InvalidDataException($"'{path}' holds no data.pkl.");
        string prefix = pickle.FullName.Substring(0, pickle.FullName.Length - "data.pkl".Length);

        object root;
        using (Stream stream = pickle.Open())
        using (MemoryStream buffer = new MemoryStream())
        {
            stream.CopyTo(buffer);
            root = new Machine(buffer.ToArray()).Run();
        }

        if (root is not Dictionary<object, object> state) throw new InvalidDataException("The pickle is not a dictionary.");

        Dictionary<string, ReferenceTensor> tensors = new Dictionary<string, ReferenceTensor>(StringComparer.Ordinal);
        foreach (KeyValuePair<object, object> entry in state)
        {
            if (entry.Key is not string name || entry.Value is not TensorRef tensor)
            {
                throw new InvalidDataException("The state dictionary holds something other than named tensors.");
            }

            tensors[name] = Load(archive, prefix, name, tensor);
        }

        return tensors;
    }

    private static ReferenceTensor Load(ZipArchive archive, string prefix, string name, TensorRef tensor)
    {
        long count = 1;
        long expected = 1;
        for (int d = tensor.Shape.Length - 1; d >= 0; d--)
        {
            if (tensor.Shape[d] != 1 && tensor.Stride[d] != expected)
            {
                throw new InvalidDataException($"'{name}' is not contiguous.");
            }

            expected *= tensor.Shape[d];
        }

        foreach (long dimension in tensor.Shape) count *= dimension;

        ZipArchiveEntry entry = archive.GetEntry(prefix + "data/" + tensor.Key)
            ?? throw new InvalidDataException($"'{name}' names a storage, '{tensor.Key}', that is not in the archive.");

        byte[] bytes;
        using (Stream stream = entry.Open())
        using (MemoryStream buffer = new MemoryStream())
        {
            stream.CopyTo(buffer);
            bytes = buffer.ToArray();
        }

        float[] values = new float[count];
        for (long i = 0; i < count; i++)
        {
            values[i] = BinaryPrimitives.ReadSingleLittleEndian(bytes.AsSpan((int)((tensor.Offset + i) * 4), 4));
        }

        return new ReferenceTensor(tensor.Shape, values);
    }

    private sealed class Global
    {
        internal Global(string name) => Name = name;

        internal string Name { get; }
    }

    private sealed class StorageRef
    {
        internal StorageRef(string key) => Key = key;

        internal string Key { get; }
    }

    private sealed class TensorRef
    {
        internal string Key { get; init; }

        internal long Offset { get; init; }

        internal long[] Shape { get; init; }

        internal long[] Stride { get; init; }
    }

    private sealed class Mark
    {
    }

    /// <summary>The pickle machine: the opcodes of protocol 2 that a state dictionary is written with.</summary>
    private sealed class Machine
    {
        private readonly byte[] data;
        private readonly Stack<object> stack = new Stack<object>();
        private readonly Dictionary<long, object> memo = new Dictionary<long, object>();
        private int at;

        internal Machine(byte[] data) => this.data = data;

        internal object Run()
        {
            while (true)
            {
                byte opcode = data[at++];
                switch (opcode)
                {
                    case 0x80: at++; break; // PROTO
                    case (byte)'c': stack.Push(new Global(Line() + "." + Line())); break; // GLOBAL
                    case (byte)'q': memo[data[at++]] = stack.Peek(); break; // BINPUT
                    case (byte)'r': memo[ReadInt32()] = stack.Peek(); break; // LONG_BINPUT
                    case (byte)'h': stack.Push(memo[data[at++]]); break; // BINGET
                    case (byte)'j': stack.Push(memo[ReadInt32()]); break; // LONG_BINGET
                    case (byte)')': stack.Push(Array.Empty<object>()); break; // EMPTY_TUPLE
                    case (byte)'}': stack.Push(new Dictionary<object, object>()); break; // EMPTY_DICT
                    case (byte)'(': stack.Push(new Mark()); break; // MARK
                    case (byte)'t': stack.Push(PopToMark()); break; // TUPLE
                    case 0x85: stack.Push(new[] { stack.Pop() }); break; // TUPLE1
                    case 0x86: { object b = stack.Pop(); object a = stack.Pop(); stack.Push(new[] { a, b }); break; } // TUPLE2
                    case 0x87: { object c = stack.Pop(); object b = stack.Pop(); object a = stack.Pop(); stack.Push(new[] { a, b, c }); break; } // TUPLE3
                    case (byte)'X': { int length = ReadInt32(); stack.Push(Encoding.UTF8.GetString(data, at, length)); at += length; break; } // BINUNICODE
                    case (byte)'K': stack.Push((long)data[at++]); break; // BININT1
                    case (byte)'M': stack.Push((long)BinaryPrimitives.ReadUInt16LittleEndian(data.AsSpan(at, 2))); at += 2; break; // BININT2
                    case (byte)'J': stack.Push((long)ReadInt32()); break; // BININT
                    case 0x88: stack.Push(true); break; // NEWTRUE
                    case 0x89: stack.Push(false); break; // NEWFALSE
                    case (byte)'N': stack.Push(null); break; // NONE
                    case (byte)'Q': stack.Push(PersistentLoad(stack.Pop())); break; // BINPERSID
                    case (byte)'R': { object[] args = (object[])stack.Pop(); object callable = stack.Pop(); stack.Push(Call(callable, args)); break; } // REDUCE
                    case (byte)'s': { object value = stack.Pop(); object key = stack.Pop(); ((Dictionary<object, object>)stack.Peek())[key] = value; break; } // SETITEM
                    case (byte)'u': // SETITEMS
                    {
                        object[] items = PopToMark();
                        Dictionary<object, object> target = (Dictionary<object, object>)stack.Peek();
                        for (int i = 0; i < items.Length; i += 2) target[items[i]] = items[i + 1];
                        break;
                    }
                    case (byte)'b': stack.Pop(); break; // BUILD: the state is metadata, and the object stays
                    case (byte)'.': return stack.Pop(); // STOP
                    default:
                        throw new InvalidDataException($"Opcode 0x{opcode:X2} at {at - 1} is not one a state dictionary uses.");
                }
            }
        }

        private static object Call(object callable, object[] args)
        {
            string name = (callable as Global)?.Name;
            if (name == "collections.OrderedDict" && args.Length == 0) return new Dictionary<object, object>();

            if (name == "torch._utils._rebuild_tensor_v2")
            {
                StorageRef storage = (StorageRef)args[0];
                return new TensorRef
                {
                    Key = storage.Key,
                    Offset = (long)args[1],
                    Shape = ((object[])args[2]).Select(v => (long)v).ToArray(),
                    Stride = ((object[])args[3]).Select(v => (long)v).ToArray(),
                };
            }

            throw new InvalidDataException($"The pickle calls '{name}', which a state dictionary does not.");
        }

        private static object PersistentLoad(object pid)
        {
            object[] parts = (object[])pid;
            if (parts.Length < 5 || (string)parts[0] != "storage" || (parts[1] as Global)?.Name != "torch.FloatStorage")
            {
                throw new InvalidDataException("A storage is not single precision.");
            }

            return new StorageRef((string)parts[2]);
        }

        private object[] PopToMark()
        {
            List<object> items = new List<object>();
            while (stack.Peek() is not Mark) items.Add(stack.Pop());
            stack.Pop();
            items.Reverse();
            return items.ToArray();
        }

        private int ReadInt32()
        {
            int value = BinaryPrimitives.ReadInt32LittleEndian(data.AsSpan(at, 4));
            at += 4;
            return value;
        }

        private string Line()
        {
            int end = Array.IndexOf(data, (byte)'\n', at);
            string line = Encoding.ASCII.GetString(data, at, end - at);
            at = end + 1;
            return line;
        }
    }
}
