using System.IO;
using System.Text;

namespace SpeechModelTester.ModelManagement.Tests;

/// <summary>
/// Writes a GGUF file of a few dozen bytes: version 3, string metadata only, no tensors. Enough for the store
/// to import it as a model layer or - with <c>general.type</c> "mmproj" - a projector layer, and nothing a
/// runner could load.
/// </summary>
internal static class TinyGguf
{
    /// <summary>GGUF's metadata value type for a string.</summary>
    private const uint StringType = 8u;

    /// <summary>The alignment a GGUF file's data section starts at by default.</summary>
    private const int Alignment = 32;

    /// <summary>
    /// Writes the file.
    /// </summary>
    /// <param name="path">Where.</param>
    /// <param name="metadata">The string metadata, key and value.</param>
    public static void Write(string path, params (string Key, string Value)[] metadata)
    {
        using var stream = new MemoryStream();
        using (var writer = new BinaryWriter(stream, Encoding.UTF8, leaveOpen: true))
        {
            writer.Write(Encoding.ASCII.GetBytes("GGUF"));
            writer.Write(3u);
            writer.Write(0UL);
            writer.Write((ulong)metadata.Length);
            foreach ((string key, string value) in metadata)
            {
                WriteString(writer, key);
                writer.Write(StringType);
                WriteString(writer, value);
            }
            while (stream.Length % Alignment != 0)
            {
                writer.Write((byte)0);
            }
        }

        File.WriteAllBytes(path, stream.ToArray());
    }

    private static void WriteString(BinaryWriter writer, string text)
    {
        byte[] bytes = Encoding.UTF8.GetBytes(text);
        writer.Write((ulong)bytes.Length);
        writer.Write(bytes);
    }
}
