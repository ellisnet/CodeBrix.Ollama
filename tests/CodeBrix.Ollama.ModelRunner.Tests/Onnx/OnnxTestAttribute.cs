using System;
using System.Text;

namespace CodeBrix.Ollama.ModelRunner.Tests;

/// <summary>
/// One attribute of a node that <see cref="OnnxGraphWriter"/> writes: its name, its type as onnx.proto numbers
/// it, and its value already encoded as the fields of an <c>AttributeProto</c>.
/// </summary>
internal sealed class OnnxTestAttribute
{
    private OnnxTestAttribute(string name, Action<OnnxTestMessage> write)
    {
        Name = name;
        WriteValue = write;
    }

    /// <summary>The attribute's name.</summary>
    internal string Name { get; }

    /// <summary>Writes the attribute's type and value fields.</summary>
    internal Action<OnnxTestMessage> WriteValue { get; }

    /// <summary>An integer attribute.</summary>
    /// <param name="name">The name.</param>
    /// <param name="value">The value.</param>
    /// <returns>The attribute.</returns>
    internal static OnnxTestAttribute Int(string name, long value) => new OnnxTestAttribute(name, message =>
    {
        message.Varint(20, 2);
        message.Varint(3, value);
    });

    /// <summary>A list-of-integers attribute, written unpacked as the schema declares it.</summary>
    /// <param name="name">The name.</param>
    /// <param name="values">The values.</param>
    /// <returns>The attribute.</returns>
    internal static OnnxTestAttribute Ints(string name, params long[] values) => new OnnxTestAttribute(name, message =>
    {
        message.Varint(20, 7);
        foreach (long value in values) message.Varint(8, value);
    });

    /// <summary>A text attribute.</summary>
    /// <param name="name">The name.</param>
    /// <param name="value">The value.</param>
    /// <returns>The attribute.</returns>
    internal static OnnxTestAttribute Text(string name, string value) => new OnnxTestAttribute(name, message =>
    {
        message.Varint(20, 3);
        message.Bytes(4, Encoding.UTF8.GetBytes(value));
    });

    /// <summary>A float attribute.</summary>
    /// <param name="name">The name.</param>
    /// <param name="value">The value.</param>
    /// <returns>The attribute.</returns>
    internal static OnnxTestAttribute Float(string name, float value) => new OnnxTestAttribute(name, message =>
    {
        message.Varint(20, 1);
        message.Fixed32(2, BitConverter.SingleToUInt32Bits(value));
    });
}
