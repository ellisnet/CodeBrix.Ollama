using System;
using System.Collections.Generic;
using System.IO;
using System.Runtime.InteropServices;

namespace CodeBrix.Ollama.ModelRunner.Tests;

/// <summary>
/// Writes a small ONNX graph - float inputs and outputs, weights, and nodes with attributes - straight into the
/// bytes of a <c>ModelProto</c>, for the tests that cannot have a fixture made for them by the Python
/// generator.
/// </summary>
/// <remarks>
/// The field numbers are onnx.proto's: ModelProto (ir_version 1, graph 7, opset_import 8), GraphProto (node 1,
/// name 2, initializer 5, input 11, output 12), NodeProto (input 1, output 2, name 3, op_type 4, attribute 5,
/// domain 7), TensorProto (dims 1, data_type 2, name 8, raw_data 9) and ValueInfoProto (name 1, type 2).
/// </remarks>
internal sealed class OnnxGraphWriter
{
    private const int FloatType = 1;
    private const int Int64Type = 7;

    private readonly List<OnnxTestMessage> _nodes = new List<OnnxTestMessage>();
    private readonly List<OnnxTestMessage> _initializers = new List<OnnxTestMessage>();
    private readonly List<OnnxTestMessage> _inputs = new List<OnnxTestMessage>();
    private readonly List<OnnxTestMessage> _outputs = new List<OnnxTestMessage>();
    private readonly long _opset;

    /// <summary>Starts a graph written against a version of the standard operator set.</summary>
    /// <param name="opset">The <c>ai.onnx</c> operator set.</param>
    internal OnnxGraphWriter(long opset = 17)
    {
        _opset = opset;
    }

    /// <summary>Declares a float input of the graph.</summary>
    /// <param name="name">Its name.</param>
    /// <param name="shape">Its shape; a negative dimension is written as a symbolic one.</param>
    /// <returns>This writer.</returns>
    internal OnnxGraphWriter Input(string name, params long[] shape)
    {
        _inputs.Add(ValueInfo(name, shape));
        return this;
    }

    /// <summary>Declares a float output of the graph, of unstated shape.</summary>
    /// <param name="name">Its name.</param>
    /// <returns>This writer.</returns>
    internal OnnxGraphWriter Output(string name)
    {
        _outputs.Add(ValueInfo(name, null));
        return this;
    }

    /// <summary>Adds a float weight.</summary>
    /// <param name="name">Its name.</param>
    /// <param name="values">Its elements, row-major.</param>
    /// <param name="shape">Its shape.</param>
    /// <returns>This writer.</returns>
    internal OnnxGraphWriter Weight(string name, float[] values, params long[] shape)
    {
        _initializers.Add(Tensor(name, FloatType, MemoryMarshal.AsBytes(values.AsSpan()).ToArray(), shape));
        return this;
    }

    /// <summary>Adds an int64 weight.</summary>
    /// <param name="name">Its name.</param>
    /// <param name="values">Its elements, row-major.</param>
    /// <param name="shape">Its shape.</param>
    /// <returns>This writer.</returns>
    internal OnnxGraphWriter Weight(string name, long[] values, params long[] shape)
    {
        _initializers.Add(Tensor(name, Int64Type, MemoryMarshal.AsBytes(values.AsSpan()).ToArray(), shape));
        return this;
    }

    /// <summary>Adds a node of the standard domain.</summary>
    /// <param name="opType">The operator.</param>
    /// <param name="name">The node's name.</param>
    /// <param name="inputs">The tensors it reads; an empty string leaves an optional input out.</param>
    /// <param name="outputs">The tensors it writes.</param>
    /// <param name="attributes">Its attributes.</param>
    /// <returns>This writer.</returns>
    internal OnnxGraphWriter Node(
        string opType, string name, string[] inputs, string[] outputs, params OnnxTestAttribute[] attributes)
    {
        OnnxTestMessage node = new OnnxTestMessage();
        foreach (string input in inputs) node.Text(1, input);
        foreach (string output in outputs) node.Text(2, output);
        node.Text(3, name);
        node.Text(4, opType);
        foreach (OnnxTestAttribute attribute in attributes)
        {
            OnnxTestMessage encoded = new OnnxTestMessage();
            encoded.Text(1, attribute.Name);
            attribute.WriteValue(encoded);
            node.Message(5, encoded);
        }

        _nodes.Add(node);
        return this;
    }

    /// <summary>The bytes of the whole model.</summary>
    /// <returns>A serialized <c>ModelProto</c>.</returns>
    internal byte[] ToArray()
    {
        OnnxTestMessage graph = new OnnxTestMessage();
        foreach (OnnxTestMessage node in _nodes) graph.Message(1, node);
        graph.Text(2, "test");
        foreach (OnnxTestMessage initializer in _initializers) graph.Message(5, initializer);
        foreach (OnnxTestMessage input in _inputs) graph.Message(11, input);
        foreach (OnnxTestMessage output in _outputs) graph.Message(12, output);

        OnnxTestMessage opset = new OnnxTestMessage();
        opset.Text(1, string.Empty);
        opset.Varint(2, _opset);

        OnnxTestMessage model = new OnnxTestMessage();
        model.Varint(1, 8);
        model.Message(7, graph);
        model.Message(8, opset);
        return model.ToArray();
    }

    /// <summary>Writes the model into a file.</summary>
    /// <param name="path">Where to write it.</param>
    /// <returns>The path.</returns>
    internal string Save(string path)
    {
        File.WriteAllBytes(path, ToArray());
        return path;
    }

    private static OnnxTestMessage Tensor(string name, int elementType, byte[] raw, long[] shape)
    {
        OnnxTestMessage tensor = new OnnxTestMessage();
        foreach (long dimension in shape) tensor.Varint(1, dimension);
        tensor.Varint(2, elementType);
        tensor.Text(8, name);
        tensor.Bytes(9, raw);
        return tensor;
    }

    private static OnnxTestMessage ValueInfo(string name, long[] shape)
    {
        OnnxTestMessage tensorType = new OnnxTestMessage();
        tensorType.Varint(1, FloatType);
        if (shape != null)
        {
            OnnxTestMessage dimensions = new OnnxTestMessage();
            for (int i = 0; i < shape.Length; i++)
            {
                OnnxTestMessage dimension = new OnnxTestMessage();
                if (shape[i] >= 0) dimension.Varint(1, shape[i]);
                else dimension.Text(2, "d" + i.ToString(System.Globalization.CultureInfo.InvariantCulture));
                dimensions.Message(1, dimension);
            }

            tensorType.Message(2, dimensions);
        }

        OnnxTestMessage type = new OnnxTestMessage();
        type.Message(1, tensorType);

        OnnxTestMessage info = new OnnxTestMessage();
        info.Text(1, name);
        info.Message(2, type);
        return info;
    }
}
