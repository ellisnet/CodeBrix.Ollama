using System;
using System.IO;
using System.Text;

namespace CodeBrix.Ollama.ModelRunner.Tests;

/// <summary>
/// The protocol-buffer wire format, as much of it as an ONNX graph needs: varints, little-endian 32-bit
/// fields, and length-delimited strings and nested messages.
/// </summary>
/// <remarks>
/// The test suite builds its convolution graphs in code because there is no Python here to build them with,
/// and the codec's own message classes are internal to CodeBrix.Ollama.Core, which this project cannot see.
/// Writing the wire format directly also means the engine's own reader is what parses the result.
/// </remarks>
internal sealed class OnnxTestMessage
{
    private readonly MemoryStream _bytes = new MemoryStream();

    /// <summary>Writes a varint field. A negative number is written as its ten-byte two's complement.</summary>
    /// <param name="field">The field number.</param>
    /// <param name="value">The value.</param>
    internal void Varint(int field, long value)
    {
        Tag(field, 0);
        Raw((ulong)value);
    }

    /// <summary>Writes a 32-bit field.</summary>
    /// <param name="field">The field number.</param>
    /// <param name="value">The value's bits.</param>
    internal void Fixed32(int field, uint value)
    {
        Tag(field, 5);
        Span<byte> bytes = stackalloc byte[4];
        System.Buffers.Binary.BinaryPrimitives.WriteUInt32LittleEndian(bytes, value);
        _bytes.Write(bytes);
    }

    /// <summary>Writes a length-delimited field.</summary>
    /// <param name="field">The field number.</param>
    /// <param name="value">The bytes.</param>
    internal void Bytes(int field, byte[] value)
    {
        Tag(field, 2);
        Raw((ulong)value.Length);
        _bytes.Write(value, 0, value.Length);
    }

    /// <summary>Writes a string field.</summary>
    /// <param name="field">The field number.</param>
    /// <param name="value">The text, written as UTF-8.</param>
    internal void Text(int field, string value) => Bytes(field, Encoding.UTF8.GetBytes(value));

    /// <summary>Writes a nested message.</summary>
    /// <param name="field">The field number.</param>
    /// <param name="value">The message.</param>
    internal void Message(int field, OnnxTestMessage value) => Bytes(field, value.ToArray());

    /// <summary>The message's bytes.</summary>
    /// <returns>A copy of everything written.</returns>
    internal byte[] ToArray() => _bytes.ToArray();

    private void Tag(int field, int wireType) => Raw((ulong)((field << 3) | wireType));

    private void Raw(ulong value)
    {
        while (value >= 0x80)
        {
            _bytes.WriteByte((byte)(value | 0x80));
            value >>= 7;
        }

        _bytes.WriteByte((byte)value);
    }
}
