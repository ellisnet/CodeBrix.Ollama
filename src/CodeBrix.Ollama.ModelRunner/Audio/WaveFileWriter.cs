using System;
using System.Buffers;
using System.Buffers.Binary;
using System.Globalization;
using System.IO;
using System.Runtime.InteropServices;
using System.Threading;
using System.Threading.Tasks;

namespace CodeBrix.Ollama.ModelRunner;

/// <summary>
/// Writes float samples out as a WAV file: a RIFF container holding a <c>WAVE</c> form, its format chunk and
/// its data chunk.
/// </summary>
/// <remarks>
/// <para>
/// THIS IS OURS, WRITTEN FROM THE PUBLISHED FORMAT and not ported from anything: Microsoft's RIFF multimedia
/// specification and its later revision for the non-PCM formats. Every number is little-endian. The file is
/// <c>RIFF</c>, the size of everything after that size field, <c>WAVE</c>, and then the chunks, each an ASCII
/// name, a 32-bit payload length and the payload, followed by one byte of padding whenever the payload is an
/// odd number of bytes long.
/// </para>
/// <para>
/// 16-BIT PCM (format tag 1) has the classic 16-byte format chunk and nothing else: 44 bytes of header.
/// 32-BIT FLOAT (format tag 3) is a non-PCM format, and the revised specification requires such a file to
/// carry the 18-byte format chunk - the PCM one plus a <c>cbSize</c> of nought, saying no extension follows -
/// and a <c>fact</c> chunk holding the number of sample frames: 58 bytes of header. Neither format can leave
/// the data chunk an odd length, but the padding rule is applied to it all the same.
/// </para>
/// <para>
/// THE 4 GiB LIMIT IS THE FORMAT'S. The RIFF size field is 32 bits, so a file whose contents after it would
/// not fit is refused rather than written with a size that wraps round and that every reader would then
/// misread. That is about 2.1 billion 16-bit samples or 1.07 billion float ones - a day of 24 kHz mono in
/// 16-bit PCM, or three hours of 48 kHz stereo in float.
/// </para>
/// </remarks>
internal static class WaveFileWriter
{
    /// <summary>The format tag of integer PCM, <c>WAVE_FORMAT_PCM</c>.</summary>
    internal const ushort PcmFormatTag = 1;

    /// <summary>The format tag of IEEE floating point, <c>WAVE_FORMAT_IEEE_FLOAT</c>.</summary>
    internal const ushort FloatFormatTag = 3;

    /// <summary>The most bytes a RIFF size field can describe.</summary>
    internal const long MaximumRiffSize = uint.MaxValue;

    /// <summary>How many samples are converted at a time when writing to a stream.</summary>
    private const int BlockSamples = 16384;

    /// <summary>How many bytes one sample takes.</summary>
    /// <param name="format">The format.</param>
    /// <returns>Two or four.</returns>
    internal static int BytesPerSample(WaveSampleFormat format) => format == WaveSampleFormat.Pcm16 ? 2 : 4;

    /// <summary>
    /// The length of a chunk with a payload of a given length: the name, the length field, the payload and any
    /// padding.
    /// </summary>
    /// <param name="payload">The payload's length.</param>
    /// <returns>The chunk's length in the file.</returns>
    internal static long ChunkLength(long payload) => 8 + payload + (payload & 1);

    /// <summary>The value of the RIFF size field: the length of everything in the file after it.</summary>
    /// <param name="sampleCount">How many samples, counting every channel.</param>
    /// <param name="format">The format.</param>
    /// <returns>The size, which may be more than the field can hold.</returns>
    internal static long RiffSize(long sampleCount, WaveSampleFormat format)
    {
        long size = 4 + ChunkLength(FormatLength(format)) + ChunkLength(sampleCount * BytesPerSample(format));
        if (format == WaveSampleFormat.Float32) size += ChunkLength(4);
        return size;
    }

    /// <summary>The length of the whole file.</summary>
    /// <param name="sampleCount">How many samples, counting every channel.</param>
    /// <param name="format">The format.</param>
    /// <returns>The length in bytes.</returns>
    internal static long FileLength(long sampleCount, WaveSampleFormat format) => 8 + RiffSize(sampleCount, format);

    /// <summary>Checks that a set of samples can be written as a WAV file.</summary>
    /// <param name="sampleCount">How many samples, counting every channel.</param>
    /// <param name="sampleRate">The sample frames per second.</param>
    /// <param name="channels">The channels the samples are interleaved over.</param>
    /// <param name="format">The format.</param>
    /// <exception cref="ArgumentOutOfRangeException">
    /// The format, the channel count or the sample rate is outside what a WAV file can describe.
    /// </exception>
    /// <exception cref="ArgumentException">
    /// The samples are not a whole number of frames, or are more than a RIFF file can hold.
    /// </exception>
    internal static void Validate(long sampleCount, int sampleRate, int channels, WaveSampleFormat format)
    {
        if (format != WaveSampleFormat.Pcm16 && format != WaveSampleFormat.Float32)
        {
            throw new ArgumentOutOfRangeException(
                nameof(format), format, "The sample format is Pcm16 or Float32.");
        }

        int bytes = BytesPerSample(format);
        if (channels < 1 || (long)channels * bytes > ushort.MaxValue)
        {
            throw new ArgumentOutOfRangeException(
                nameof(channels), channels,
                "A WAV file of this format holds between 1 and "
                + (ushort.MaxValue / bytes).ToString(CultureInfo.InvariantCulture) + " channels.");
        }

        if (sampleRate < 1 || (long)sampleRate * channels * bytes > uint.MaxValue)
        {
            throw new ArgumentOutOfRangeException(
                nameof(sampleRate), sampleRate,
                "The sample rate must be at least 1, and its bytes per second must fit the format's 32-bit field.");
        }

        if (sampleCount % channels != 0)
        {
            throw new ArgumentException(
                "The samples are interleaved over " + channels.ToString(CultureInfo.InvariantCulture)
                + " channels, so their count must be a multiple of that, and "
                + sampleCount.ToString(CultureInfo.InvariantCulture) + " is not.",
                "samples");
        }

        long riff = RiffSize(sampleCount, format);
        if (riff > MaximumRiffSize)
        {
            throw new ArgumentException(
                "These " + sampleCount.ToString(CultureInfo.InvariantCulture) + " samples make a RIFF body of "
                + riff.ToString(CultureInfo.InvariantCulture) + " bytes, and a WAV file's 32-bit size field holds"
                + " at most " + MaximumRiffSize.ToString(CultureInfo.InvariantCulture)
                + " (4 GiB). Write the audio as several files.",
                "samples");
        }
    }

    /// <summary>Everything in the file before the first sample.</summary>
    /// <param name="sampleCount">How many samples, counting every channel.</param>
    /// <param name="sampleRate">The sample frames per second.</param>
    /// <param name="channels">The channels.</param>
    /// <param name="format">The format.</param>
    /// <returns>44 bytes for 16-bit PCM and 58 for float.</returns>
    /// <remarks>The arguments must already have passed <see cref="Validate"/>.</remarks>
    internal static byte[] Header(long sampleCount, int sampleRate, int channels, WaveSampleFormat format)
    {
        bool floating = format == WaveSampleFormat.Float32;
        int bytes = BytesPerSample(format);
        int formatLength = FormatLength(format);
        byte[] header = new byte[12 + 8 + formatLength + (floating ? 12 : 0) + 8];
        Span<byte> at = header;

        Name(ref at, "RIFF");
        UInt32(ref at, (uint)RiffSize(sampleCount, format));
        Name(ref at, "WAVE");

        Name(ref at, "fmt ");
        UInt32(ref at, (uint)formatLength);
        UInt16(ref at, floating ? FloatFormatTag : PcmFormatTag);
        UInt16(ref at, (ushort)channels);
        UInt32(ref at, (uint)sampleRate);
        UInt32(ref at, (uint)((long)sampleRate * channels * bytes));
        UInt16(ref at, (ushort)(channels * bytes));
        UInt16(ref at, (ushort)(bytes * 8));
        if (floating)
        {
            // cbSize: no extension follows. Then the fact chunk, which every non-PCM file must carry: the
            // number of sample frames, one per instant whatever the channel count.
            UInt16(ref at, 0);
            Name(ref at, "fact");
            UInt32(ref at, 4);
            UInt32(ref at, (uint)(sampleCount / channels));
        }

        Name(ref at, "data");
        UInt32(ref at, (uint)(sampleCount * bytes));
        return header;
    }

    /// <summary>
    /// Converts a sample to 16-bit PCM: clamped to [-1, 1], multiplied by 32,767 and rounded to the nearest
    /// integer, a tie going away from zero. NaN becomes nought.
    /// </summary>
    /// <param name="sample">The sample.</param>
    /// <returns>A value from -32,767 to 32,767.</returns>
    /// <remarks>
    /// The product is taken in double precision, where it is exact - a float has 24 bits of significand and
    /// 32,767 needs 15 - so the rounding is of the true product and never of a product already rounded once.
    /// </remarks>
    internal static short ToPcm16(float sample)
    {
        if (float.IsNaN(sample)) return 0;

        double clamped = Math.Clamp((double)sample, -1.0, 1.0);
        return (short)Math.Round(clamped * 32767.0, MidpointRounding.AwayFromZero);
    }

    /// <summary>Converts samples into the little-endian bytes of the data chunk.</summary>
    /// <param name="samples">The samples.</param>
    /// <param name="destination">Where to write them; exactly as long as they need.</param>
    /// <param name="format">The format.</param>
    internal static void Encode(ReadOnlySpan<float> samples, Span<byte> destination, WaveSampleFormat format)
    {
        if (format == WaveSampleFormat.Pcm16)
        {
            for (int i = 0; i < samples.Length; i++)
            {
                BinaryPrimitives.WriteInt16LittleEndian(destination.Slice(i * 2, 2), ToPcm16(samples[i]));
            }

            return;
        }

        if (BitConverter.IsLittleEndian)
        {
            // A float sample is written as its own bits, so the processor's own layout already is the file's.
            MemoryMarshal.AsBytes(samples).CopyTo(destination);
            return;
        }

        for (int i = 0; i < samples.Length; i++)
        {
            BinaryPrimitives.WriteSingleLittleEndian(destination.Slice(i * 4, 4), samples[i]);
        }
    }

    /// <summary>Writes a whole WAV file into memory.</summary>
    /// <param name="samples">The samples, interleaved when there is more than one channel.</param>
    /// <param name="sampleRate">The sample frames per second.</param>
    /// <param name="channels">The channels.</param>
    /// <param name="format">The format.</param>
    /// <returns>The file's bytes.</returns>
    internal static byte[] Write(ReadOnlySpan<float> samples, int sampleRate, int channels, WaveSampleFormat format)
    {
        Validate(samples.Length, sampleRate, channels, format);
        long length = FileLength(samples.Length, format);
        if (length > Array.MaxLength)
        {
            throw new ArgumentException(
                "A WAV file of " + length.ToString(CultureInfo.InvariantCulture)
                + " bytes is larger than a .NET array can hold; write it to a stream or a file instead.",
                nameof(samples));
        }

        byte[] header = Header(samples.Length, sampleRate, channels, format);
        byte[] file = new byte[length];
        header.CopyTo(file, 0);

        // The array starts zeroed, so the padding byte an odd data chunk would need is already there.
        Encode(samples, file.AsSpan(header.Length, samples.Length * BytesPerSample(format)), format);
        return file;
    }

    /// <summary>Writes a whole WAV file to a stream, converting the samples a block at a time.</summary>
    /// <param name="stream">The stream, positioned where the file is to start.</param>
    /// <param name="samples">The samples, interleaved when there is more than one channel.</param>
    /// <param name="sampleRate">The sample frames per second.</param>
    /// <param name="channels">The channels.</param>
    /// <param name="format">The format.</param>
    /// <param name="cancellationToken">A token to cancel the write.</param>
    /// <returns>A task that completes when the last byte has been handed to the stream.</returns>
    /// <remarks>The arguments must already have passed <see cref="Validate"/>.</remarks>
    internal static async Task WriteAsync(
        Stream stream, ReadOnlyMemory<float> samples, int sampleRate, int channels, WaveSampleFormat format,
        CancellationToken cancellationToken)
    {
        byte[] header = Header(samples.Length, sampleRate, channels, format);
        await stream.WriteAsync(header, cancellationToken).ConfigureAwait(false);

        int bytes = BytesPerSample(format);
        byte[] buffer = ArrayPool<byte>.Shared.Rent(BlockSamples * bytes);
        try
        {
            for (int at = 0; at < samples.Length; at += BlockSamples)
            {
                int count = Math.Min(BlockSamples, samples.Length - at);
                Encode(samples.Span.Slice(at, count), buffer.AsSpan(0, count * bytes), format);
                await stream.WriteAsync(buffer.AsMemory(0, count * bytes), cancellationToken).ConfigureAwait(false);
            }

            if (((long)samples.Length * bytes & 1) != 0)
            {
                buffer[0] = 0;
                await stream.WriteAsync(buffer.AsMemory(0, 1), cancellationToken).ConfigureAwait(false);
            }
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(buffer);
        }
    }

    private static int FormatLength(WaveSampleFormat format) => format == WaveSampleFormat.Pcm16 ? 16 : 18;

    private static void Name(ref Span<byte> at, string name)
    {
        for (int i = 0; i < 4; i++) at[i] = (byte)name[i];
        at = at.Slice(4);
    }

    private static void UInt16(ref Span<byte> at, ushort value)
    {
        BinaryPrimitives.WriteUInt16LittleEndian(at, value);
        at = at.Slice(2);
    }

    private static void UInt32(ref Span<byte> at, uint value)
    {
        BinaryPrimitives.WriteUInt32LittleEndian(at, value);
        at = at.Slice(4);
    }
}
