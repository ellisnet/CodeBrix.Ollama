using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Runtime.InteropServices;
using System.Threading;
using System.Threading.Tasks;
using CodeBrix.Ollama.Core;

namespace CodeBrix.Ollama.ModelManager;

/// <summary>
/// Writes one VoxCPM2 graph: its nodes, its inputs and outputs, and its initializers - every initializer of
/// <see cref="ExternalThreshold"/> bytes or more streamed straight into a side file beside the graph as it is
/// made, so that a graph with more than a gigabyte of weights is never held in memory as a whole and the
/// <c>.onnx</c> file itself stays a few hundred kilobytes.
/// </summary>
/// <remarks>
/// <para>
/// THE SIDE FILE follows ONNX's external-data convention: each large initializer carries
/// <c>location</c> (the side file's name, relative to the graph), <c>offset</c> and <c>length</c>, and
/// <c>data_location</c> EXTERNAL. The side file is named after the graph with <c>.data</c> appended.
/// </para>
/// <para>
/// EVERY VALUE IS DEFINED BEFORE IT IS READ. A node whose input is not a graph input, an initializer or the
/// output of an earlier node is refused as it is added, and <see cref="SaveAsync"/> refuses a graph with an
/// initializer no node reads - so a builder mistake fails the export rather than writing a graph that a runtime
/// would refuse or, worse, run.
/// </para>
/// </remarks>
internal sealed class VoxCpm2GraphWriter : IAsyncDisposable
{
    /// <summary>The <c>ai.onnx</c> operator set every graph is written against.</summary>
    internal const long OpsetVersion = 17;

    /// <summary>The version of the contributed domain the graphs that use it import.</summary>
    internal const long ContribOpsetVersion = 1;

    /// <summary>The ONNX IR version that goes with <see cref="OpsetVersion"/>.</summary>
    internal const long IrVersion = 8;

    /// <summary>The contributed operators' domain.</summary>
    internal const string ContribDomain = "com.microsoft";

    /// <summary>The producer every graph names.</summary>
    internal const string ProducerName = "CodeBrix.Ollama.ModelManager";

    /// <summary>The smallest initializer, in bytes, that goes to the side file; smaller ones stay in the graph.</summary>
    internal const int ExternalThreshold = 1024;

    /// <summary>What every single-output node's output is called after the node's own name.</summary>
    internal const string OutputSuffix = "_output";

    private readonly HashSet<string> _defined = new HashSet<string>(StringComparer.Ordinal);
    private readonly HashSet<string> _initializers = new HashSet<string>(StringComparer.Ordinal);
    private readonly HashSet<string> _nodeNames = new HashSet<string>(StringComparer.Ordinal);
    private readonly HashSet<string> _read = new HashSet<string>(StringComparer.Ordinal);
    private readonly FileStream _data;
    private bool _usesContrib;

    private VoxCpm2GraphWriter(string graphName, string docString, string dataFileName, FileStream data)
    {
        Graph = new OnnxGraphProto { Name = graphName, DocString = docString };
        DataFileName = dataFileName;
        _data = data;
    }

    /// <summary>The graph being written.</summary>
    internal OnnxGraphProto Graph { get; }

    /// <summary>The side file's name, relative to the graph, or <see langword="null"/> when everything stays inline.</summary>
    internal string DataFileName { get; }

    /// <summary>The bytes written to the side file so far.</summary>
    internal long DataBytes => _data?.Length ?? 0;

    /// <summary>Whether a node of the contributed domain has been added.</summary>
    internal bool UsesContribDomain => _usesContrib;

    /// <summary>
    /// Starts a graph.
    /// </summary>
    /// <param name="graphName">The graph's name.</param>
    /// <param name="docString">What the graph is, for whoever opens it.</param>
    /// <param name="directory">The folder the side file goes into, or <see langword="null"/> to keep every
    /// initializer inside the graph.</param>
    /// <param name="graphFileName">The graph's file name; the side file is this with <c>.data</c> appended.</param>
    /// <returns>The writer.</returns>
    internal static VoxCpm2GraphWriter Create(string graphName, string docString, string directory,
        string graphFileName)
    {
        if (directory == null)
        {
            return new VoxCpm2GraphWriter(graphName, docString, null, null);
        }

        Directory.CreateDirectory(directory);
        string dataFileName = graphFileName + ".data";
        var data = new FileStream(Path.Combine(directory, dataFileName), FileMode.Create, FileAccess.ReadWrite,
            FileShare.None, 1 << 20, FileOptions.Asynchronous | FileOptions.SequentialScan);
        return new VoxCpm2GraphWriter(graphName, docString, dataFileName, data);
    }

    /// <summary>Declares a graph input.</summary>
    /// <param name="name">The input's name.</param>
    /// <param name="type">Its element type.</param>
    /// <param name="dimensions">Its dimensions: a <see cref="long"/> for a fixed one, a <see cref="string"/> for a symbolic one.</param>
    /// <returns>The name.</returns>
    internal string Input(string name, OnnxTensorDataType type, params object[] dimensions)
    {
        Define(name);
        Graph.Inputs.Add(ValueInfo(name, type, dimensions));
        return name;
    }

    /// <summary>Declares a graph output, which must already be the output of a node.</summary>
    /// <param name="name">The output's name.</param>
    /// <param name="type">Its element type.</param>
    /// <param name="dimensions">Its dimensions: a <see cref="long"/> for a fixed one, a <see cref="string"/> for a symbolic one.</param>
    internal void Output(string name, OnnxTensorDataType type, params object[] dimensions)
    {
        if (!_defined.Contains(name))
        {
            throw new InvalidOperationException("The graph " + Graph.Name + " declares the output " + name +
                ", which no node writes.");
        }

        Graph.Outputs.Add(ValueInfo(name, type, dimensions));
    }

    /// <summary>Adds a node of the standard domain with one output, named after the node.</summary>
    internal string Node(string opType, string name, IReadOnlyList<string> inputs,
        params OnnxAttributeProto[] attributes)
    {
        return Node(opType, string.Empty, name, inputs, new[] { name + OutputSuffix }, attributes)[0];
    }

    /// <summary>Adds a node of the standard domain with one output under a name of the caller's choosing.</summary>
    internal string NodeTo(string opType, string name, IReadOnlyList<string> inputs, string output,
        params OnnxAttributeProto[] attributes)
    {
        return Node(opType, string.Empty, name, inputs, new[] { output }, attributes)[0];
    }

    /// <summary>Adds a node of any domain with the outputs the caller names; an empty name leaves that output out.</summary>
    internal IReadOnlyList<string> Node(string opType, string domain, string name, IReadOnlyList<string> inputs,
        IReadOnlyList<string> outputs, params OnnxAttributeProto[] attributes)
    {
        if (!_nodeNames.Add(name))
        {
            throw new InvalidOperationException("The graph " + Graph.Name + " already has a node called " + name + ".");
        }

        foreach (string input in inputs)
        {
            if (string.IsNullOrEmpty(input))
            {
                continue;
            }

            if (!_defined.Contains(input))
            {
                throw new InvalidOperationException("The node " + name + " of " + Graph.Name + " reads " + input +
                    ", which nothing has defined yet.");
            }

            _read.Add(input);
        }

        var node = new OnnxNodeProto { OpType = opType, Name = name };
        if (!string.IsNullOrEmpty(domain))
        {
            node.Domain = domain;
            if (string.Equals(domain, ContribDomain, StringComparison.Ordinal))
            {
                _usesContrib = true;
            }
        }

        node.Inputs.AddRange(inputs);
        foreach (string output in outputs)
        {
            if (!string.IsNullOrEmpty(output))
            {
                Define(output);
            }

            node.Outputs.Add(output ?? string.Empty);
        }

        node.Attributes.AddRange(attributes);
        Graph.Nodes.Add(node);
        return node.Outputs;
    }

    /// <summary>Adds a single-precision initializer.</summary>
    internal async Task<string> FloatAsync(string name, IReadOnlyList<long> dimensions, float[] values,
        CancellationToken cancellationToken)
    {
        RequireCount(name, dimensions, values.LongLength);
        byte[] bytes = BitConverter.IsLittleEndian ? MemoryMarshal.AsBytes(values.AsSpan()).ToArray() : Swap(values);
        return await BytesAsync(name, OnnxTensorDataType.Float, dimensions, bytes, cancellationToken)
            .ConfigureAwait(false);
    }

    /// <summary>Adds an initializer whose bytes are already laid out.</summary>
    internal async Task<string> BytesAsync(string name, OnnxTensorDataType type, IReadOnlyList<long> dimensions,
        byte[] bytes, CancellationToken cancellationToken)
    {
        OnnxTensorProto tensor = NewTensor(name, type, dimensions);
        if (_data == null || bytes.Length < ExternalThreshold)
        {
            tensor.RawData = bytes;
        }
        else
        {
            long offset = _data.Position;
            await _data.WriteAsync(bytes, cancellationToken).ConfigureAwait(false);
            MarkExternal(tensor, offset, bytes.LongLength);
        }

        Graph.Initializers.Add(tensor);
        return name;
    }

    /// <summary>
    /// Adds an initializer whose bytes a callback writes straight into the side file, for a tensor too large to
    /// lay out in memory first. Without a side file the bytes are gathered in memory instead.
    /// </summary>
    internal async Task<string> StreamedAsync(string name, OnnxTensorDataType type, IReadOnlyList<long> dimensions,
        long length, Func<Stream, CancellationToken, Task> write, CancellationToken cancellationToken)
    {
        OnnxTensorProto tensor = NewTensor(name, type, dimensions);
        if (_data == null)
        {
            using var buffer = new MemoryStream();
            await write(buffer, cancellationToken).ConfigureAwait(false);
            RequireLength(name, buffer.Length, length);
            tensor.RawData = buffer.ToArray();
        }
        else
        {
            long offset = _data.Position;
            await write(_data, cancellationToken).ConfigureAwait(false);
            RequireLength(name, _data.Position - offset, length);
            MarkExternal(tensor, offset, length);
        }

        Graph.Initializers.Add(tensor);
        return name;
    }

    /// <summary>Adds a one-dimensional 64-bit integer initializer, kept inside the graph.</summary>
    internal string Int64s(string name, params long[] values)
    {
        if (_initializers.Contains(name))
        {
            return name;
        }

        OnnxTensorProto tensor = NewTensor(name, OnnxTensorDataType.Int64, new long[] { values.Length });
        var bytes = new byte[values.Length * sizeof(long)];
        for (int i = 0; i < values.Length; i++)
        {
            BinaryPrimitives.WriteInt64LittleEndian(bytes.AsSpan(i * sizeof(long)), values[i]);
        }

        tensor.RawData = bytes;
        Graph.Initializers.Add(tensor);
        return name;
    }

    /// <summary>Adds a scalar 64-bit integer initializer, kept inside the graph.</summary>
    internal string Int64Scalar(string name, long value)
    {
        if (_initializers.Contains(name))
        {
            return name;
        }

        OnnxTensorProto tensor = NewTensor(name, OnnxTensorDataType.Int64, Array.Empty<long>());
        var bytes = new byte[sizeof(long)];
        BinaryPrimitives.WriteInt64LittleEndian(bytes, value);
        tensor.RawData = bytes;
        Graph.Initializers.Add(tensor);
        return name;
    }

    /// <summary>Adds a scalar single-precision initializer, kept inside the graph.</summary>
    internal string FloatScalar(string name, float value)
    {
        if (_initializers.Contains(name))
        {
            return name;
        }

        OnnxTensorProto tensor = NewTensor(name, OnnxTensorDataType.Float, Array.Empty<long>());
        var bytes = new byte[sizeof(float)];
        BinaryPrimitives.WriteSingleLittleEndian(bytes, value);
        tensor.RawData = bytes;
        Graph.Initializers.Add(tensor);
        return name;
    }

    /// <summary>
    /// Finishes the graph: refuses an initializer no node reads, flushes the side file and writes the
    /// <c>.onnx</c> file.
    /// </summary>
    /// <param name="path">The graph file's path.</param>
    /// <param name="producerVersion">The version the model records for its producer.</param>
    /// <param name="cancellationToken">A token that cancels the write.</param>
    /// <returns>The model that was written.</returns>
    internal async Task<OnnxModelProto> SaveAsync(string path, string producerVersion,
        CancellationToken cancellationToken)
    {
        OnnxModelProto model = Finish(producerVersion);
        if (_data != null)
        {
            await _data.FlushAsync(cancellationToken).ConfigureAwait(false);
        }

        byte[] encoded = OnnxModel.FromProto(model, Path.GetDirectoryName(Path.GetFullPath(path))).Serialize();
        await File.WriteAllBytesAsync(path, encoded, cancellationToken).ConfigureAwait(false);
        return model;
    }

    /// <summary>
    /// Finishes the graph in memory: refuses an initializer no node reads, and wraps the graph in a model with its
    /// operator sets.
    /// </summary>
    /// <param name="producerVersion">The version the model records for its producer.</param>
    /// <returns>The model.</returns>
    internal OnnxModelProto Finish(string producerVersion)
    {
        var unused = new List<string>();
        foreach (OnnxTensorProto initializer in Graph.Initializers)
        {
            if (!_read.Contains(initializer.Name))
            {
                unused.Add(initializer.Name);
            }
        }

        if (unused.Count > 0)
        {
            throw new InvalidOperationException("The graph " + Graph.Name + " holds initializers no node reads: " +
                string.Join(", ", unused) + ".");
        }

        var model = new OnnxModelProto
        {
            IrVersion = IrVersion,
            ProducerName = ProducerName,
            ProducerVersion = producerVersion,
            Graph = Graph
        };
        model.OpsetImports.Add(new OnnxOperatorSetId { Domain = string.Empty, Version = OpsetVersion });
        if (_usesContrib)
        {
            model.OpsetImports.Add(new OnnxOperatorSetId { Domain = ContribDomain, Version = ContribOpsetVersion });
        }

        return model;
    }

    /// <inheritdoc />
    public async ValueTask DisposeAsync()
    {
        if (_data != null)
        {
            await _data.DisposeAsync().ConfigureAwait(false);
        }
    }

    /// <summary>An attribute holding one integer.</summary>
    internal static OnnxAttributeProto Int(string name, long value) => OnnxAttributeProto.CreateInt(name, value);

    /// <summary>An attribute holding one float.</summary>
    internal static OnnxAttributeProto Float(string name, float value) => new OnnxAttributeProto
    {
        Name = name,
        Float = value,
        AttributeType = (int)OnnxAttributeType.Float
    };

    /// <summary>An attribute holding a list of integers.</summary>
    internal static OnnxAttributeProto Ints(string name, params long[] values)
    {
        var attribute = new OnnxAttributeProto { Name = name, AttributeType = (int)OnnxAttributeType.Ints };
        attribute.Ints.AddRange(values);
        return attribute;
    }

    private void Define(string name)
    {
        if (!_defined.Add(name))
        {
            throw new InvalidOperationException("The graph " + Graph.Name + " defines " + name + " twice.");
        }
    }

    private OnnxTensorProto NewTensor(string name, OnnxTensorDataType type, IReadOnlyList<long> dimensions)
    {
        if (!_initializers.Add(name))
        {
            throw new InvalidOperationException("The graph " + Graph.Name + " already has an initializer " + name +
                ".");
        }

        Define(name);
        var tensor = new OnnxTensorProto { Name = name, DataType = (int)type };
        tensor.Dimensions.AddRange(dimensions);
        return tensor;
    }

    private void MarkExternal(OnnxTensorProto tensor, long offset, long length)
    {
        tensor.ExternalData.Add(OnnxStringStringEntry.Create(OnnxModel.ExternalLocationKey, DataFileName));
        tensor.ExternalData.Add(OnnxStringStringEntry.Create(OnnxModel.ExternalOffsetKey,
            offset.ToString(CultureInfo.InvariantCulture)));
        tensor.ExternalData.Add(OnnxStringStringEntry.Create(OnnxModel.ExternalLengthKey,
            length.ToString(CultureInfo.InvariantCulture)));
        tensor.DataLocation = (int)OnnxDataLocation.External;
    }

    private static void RequireCount(string name, IReadOnlyList<long> dimensions, long count)
    {
        long expected = 1;
        foreach (long dimension in dimensions)
        {
            expected = checked(expected * dimension);
        }

        if (expected != count)
        {
            throw new ArgumentException("The initializer " + name + " has " + count + " values for a shape that " +
                "holds " + expected + ".", nameof(dimensions));
        }
    }

    private static void RequireLength(string name, long written, long expected)
    {
        if (written != expected)
        {
            throw new InvalidOperationException("The initializer " + name + " was written as " + written +
                " bytes where " + expected + " were expected.");
        }
    }

    private static byte[] Swap(float[] values)
    {
        var bytes = new byte[values.Length * sizeof(float)];
        for (int i = 0; i < values.Length; i++)
        {
            BinaryPrimitives.WriteSingleLittleEndian(bytes.AsSpan(i * sizeof(float)), values[i]);
        }

        return bytes;
    }

    private static OnnxValueInfoProto ValueInfo(string name, OnnxTensorDataType type, object[] dimensions)
    {
        var shape = new OnnxTensorShapeProto();
        foreach (object dimension in dimensions)
        {
            shape.Dimensions.Add(dimension is string symbol
                ? new OnnxTensorShapeDimension { DimensionParameter = symbol }
                : new OnnxTensorShapeDimension { DimensionValue = Convert.ToInt64(dimension, CultureInfo.InvariantCulture) });
        }

        return new OnnxValueInfoProto
        {
            Name = name,
            Type = new OnnxTypeProto
            {
                TensorType = new OnnxTensorTypeProto { ElementType = (int)type, Shape = shape }
            }
        };
    }
}
