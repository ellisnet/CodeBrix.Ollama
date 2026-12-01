using System;
using System.Buffers.Binary;
using System.Globalization;
using System.Text;

namespace CodeBrix.Ollama.ModelRunner;

/// <summary>
/// Reads back the two kinds of WAV file <see cref="WaveFileWriter"/> writes: 16-bit integer PCM and 32-bit
/// IEEE float.
/// </summary>
/// <remarks>
/// <para>
/// It walks the chunks of the <c>WAVE</c> form in order, honouring the padding byte after an odd-length
/// payload and skipping any chunk it does not use, so a file another program wrote in one of the two formats
/// reads as well as one of this library's. Anything else - another bit depth, a compressed format, the
/// extensible format header - is refused with the reason, and so is a file cut short.
/// </para>
/// <para>
/// It is internal: what the library hands an application is the writer. It is here so that what was written
/// can be read back and checked, and for a driver that will one day need to read a reference recording.
/// </para>
/// </remarks>
internal static class WaveFileReader
{
    /// <summary>Reads a WAV file.</summary>
    /// <param name="bytes">The whole file.</param>
    /// <returns>What it holds.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="bytes"/> is <see langword="null"/>.</exception>
    /// <exception cref="ArgumentException">It is not a WAV file of one of the two formats, or it is cut short.</exception>
    internal static WaveFileContents Read(byte[] bytes)
    {
        if (bytes == null) throw new ArgumentNullException(nameof(bytes));

        if (bytes.Length < 12 || Name(bytes, 0) != "RIFF" || Name(bytes, 8) != "WAVE")
        {
            throw new ArgumentException("This is not a RIFF file holding a WAVE form.", nameof(bytes));
        }

        long end = 8L + BinaryPrimitives.ReadUInt32LittleEndian(bytes.AsSpan(4));
        if (end > bytes.Length)
        {
            throw new ArgumentException(
                "The file's RIFF size says it is " + end.ToString(CultureInfo.InvariantCulture)
                + " bytes long and it is cut short at " + bytes.Length.ToString(CultureInfo.InvariantCulture) + ".",
                nameof(bytes));
        }

        int tag = -1, channels = 0, sampleRate = 0, blockAlign = 0, bits = 0;
        long factFrames = -1, dataAt = -1, dataLength = 0;
        long at = 12;
        while (at + 8 <= end)
        {
            string name = Name(bytes, (int)at);
            long length = BinaryPrimitives.ReadUInt32LittleEndian(bytes.AsSpan((int)at + 4));
            long payload = at + 8;
            if (payload + length > end)
            {
                throw new ArgumentException(
                    "The '" + name + "' chunk runs past the end of the file.", nameof(bytes));
            }

            Span<byte> body = bytes.AsSpan((int)payload, (int)length);
            switch (name)
            {
                case "fmt ":
                    if (length < 16)
                    {
                        throw new ArgumentException("The format chunk is shorter than 16 bytes.", nameof(bytes));
                    }

                    tag = BinaryPrimitives.ReadUInt16LittleEndian(body);
                    channels = BinaryPrimitives.ReadUInt16LittleEndian(body.Slice(2));
                    sampleRate = (int)Math.Min(int.MaxValue, BinaryPrimitives.ReadUInt32LittleEndian(body.Slice(4)));
                    blockAlign = BinaryPrimitives.ReadUInt16LittleEndian(body.Slice(12));
                    bits = BinaryPrimitives.ReadUInt16LittleEndian(body.Slice(14));
                    break;
                case "fact":
                    if (length >= 4) factFrames = BinaryPrimitives.ReadUInt32LittleEndian(body);
                    break;
                case "data":
                    dataAt = payload;
                    dataLength = length;
                    break;
            }

            at = payload + length + (length & 1);
        }

        WaveSampleFormat format;
        if (tag == WaveFileWriter.PcmFormatTag && bits == 16) format = WaveSampleFormat.Pcm16;
        else if (tag == WaveFileWriter.FloatFormatTag && bits == 32) format = WaveSampleFormat.Float32;
        else
        {
            throw new ArgumentException(
                tag < 0
                    ? "The file has no format chunk."
                    : "The file is format " + tag.ToString(CultureInfo.InvariantCulture) + " at "
                        + bits.ToString(CultureInfo.InvariantCulture)
                        + " bits a sample; this reader reads 16-bit PCM and 32-bit float.",
                nameof(bytes));
        }

        int size = WaveFileWriter.BytesPerSample(format);
        if (channels < 1 || blockAlign != channels * size)
        {
            throw new ArgumentException(
                "The format chunk's channel count and block alignment do not agree.", nameof(bytes));
        }

        if (dataAt < 0 || dataLength % blockAlign != 0)
        {
            throw new ArgumentException(
                dataAt < 0 ? "The file has no data chunk." : "The data chunk is not a whole number of frames.",
                nameof(bytes));
        }

        float[] samples = new float[dataLength / size];
        ReadOnlySpan<byte> data = bytes.AsSpan((int)dataAt, (int)dataLength);
        for (int i = 0; i < samples.Length; i++)
        {
            samples[i] = format == WaveSampleFormat.Pcm16
                ? BinaryPrimitives.ReadInt16LittleEndian(data.Slice(i * 2)) / 32767f
                : BinaryPrimitives.ReadSingleLittleEndian(data.Slice(i * 4));
        }

        return new WaveFileContents(format, sampleRate, channels, factFrames, samples);
    }

    private static string Name(byte[] bytes, int at) => Encoding.ASCII.GetString(bytes, at, 4);
}
