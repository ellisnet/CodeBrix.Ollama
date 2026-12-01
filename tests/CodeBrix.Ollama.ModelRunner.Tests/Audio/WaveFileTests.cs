using System;
using System.Buffers.Binary;
using System.IO;
using System.Threading;
using System.Threading.Tasks;
using CodeBrix.Ollama.ModelRunner;
using SilverAssertions;
using Xunit;

namespace CodeBrix.Ollama.ModelRunner.Tests;

/// <summary>
/// WAV files written in both formats: every header byte against a hand-written file, the conversion of a
/// sample to 16 bits at every edge, the empty file, a stereo file, the three ways of writing, and every
/// argument that is refused.
/// </summary>
/// <remarks>
/// The expected files below were written out by hand from the RIFF specification, field by field, rather than
/// produced by another program, so that they say what the format requires and not what some writer does.
/// </remarks>
public sealed class WaveFileTests
{
    /// <summary>A 16-bit PCM file is the classic 44-byte header and the samples, little-endian.</summary>
    [Fact]
    public void Write_pcm16_writes_the_exact_file()
    {
        //Arrange
        byte[] expected =
        {
            0x52, 0x49, 0x46, 0x46, // "RIFF"
            0x2A, 0x00, 0x00, 0x00, // 42 bytes follow: 4 + 24 + 14
            0x57, 0x41, 0x56, 0x45, // "WAVE"
            0x66, 0x6D, 0x74, 0x20, // "fmt "
            0x10, 0x00, 0x00, 0x00, // 16 bytes of format
            0x01, 0x00, // WAVE_FORMAT_PCM
            0x01, 0x00, // one channel
            0xC0, 0x5D, 0x00, 0x00, // 24,000 frames a second
            0x80, 0xBB, 0x00, 0x00, // 48,000 bytes a second
            0x02, 0x00, // two bytes a frame
            0x10, 0x00, // sixteen bits a sample
            0x64, 0x61, 0x74, 0x61, // "data"
            0x06, 0x00, 0x00, 0x00, // six bytes of samples
            0x00, 0x00, // 0
            0x00, 0x40, // 0.5 -> 16,383.5 -> 16,384
            0x00, 0xC0, // -0.5 -> -16,384
        };

        //Act
        byte[] file = WaveFile.Write(new[] { 0f, 0.5f, -0.5f }, 24000, 1, WaveSampleFormat.Pcm16);

        //Assert
        file.Should().Equal(expected);
    }

    /// <summary>
    /// A float file carries the 18-byte format chunk with a cbSize of nought and a fact chunk holding the frame
    /// count, and the samples as their own bits.
    /// </summary>
    [Fact]
    public void Write_float32_writes_the_exact_file()
    {
        //Arrange
        byte[] expected =
        {
            0x52, 0x49, 0x46, 0x46, // "RIFF"
            0x3E, 0x00, 0x00, 0x00, // 62 bytes follow: 4 + 26 + 12 + 20
            0x57, 0x41, 0x56, 0x45, // "WAVE"
            0x66, 0x6D, 0x74, 0x20, // "fmt "
            0x12, 0x00, 0x00, 0x00, // 18 bytes of format
            0x03, 0x00, // WAVE_FORMAT_IEEE_FLOAT
            0x01, 0x00, // one channel
            0x80, 0xBB, 0x00, 0x00, // 48,000 frames a second
            0x00, 0xEE, 0x02, 0x00, // 192,000 bytes a second
            0x04, 0x00, // four bytes a frame
            0x20, 0x00, // thirty-two bits a sample
            0x00, 0x00, // cbSize: no extension
            0x66, 0x61, 0x63, 0x74, // "fact"
            0x04, 0x00, 0x00, 0x00, // four bytes
            0x03, 0x00, 0x00, 0x00, // three frames
            0x64, 0x61, 0x74, 0x61, // "data"
            0x0C, 0x00, 0x00, 0x00, // twelve bytes of samples
            0x00, 0x00, 0x00, 0x00, // 0
            0x00, 0x00, 0x80, 0x3F, // 1
            0x00, 0x00, 0x00, 0xBF, // -0.5
        };

        //Act
        byte[] file = WaveFile.Write(new[] { 0f, 1f, -0.5f }, 48000, 1, WaveSampleFormat.Float32);

        //Assert
        file.Should().Equal(expected);
    }

    /// <summary>A sample is clamped, scaled by 32,767 and rounded to the nearest, a tie away from zero.</summary>
    /// <param name="sample">The sample.</param>
    /// <param name="expected">The 16-bit value the file must hold.</param>
    [Theory]
    [InlineData(0f, 0)]
    [InlineData(1f, 32767)]
    [InlineData(-1f, -32767)]
    [InlineData(1.5f, 32767)]
    [InlineData(-2f, -32767)]
    [InlineData(float.PositiveInfinity, 32767)]
    [InlineData(float.NegativeInfinity, -32767)]
    [InlineData(float.NaN, 0)]
    [InlineData(0.5f, 16384)]
    [InlineData(-0.5f, -16384)]
    [InlineData(0.25f, 8192)]
    [InlineData(-0.25f, -8192)]
    [InlineData(0.1f, 3277)]
    [InlineData(-0.1f, -3277)]
    [InlineData(1e-5f, 0)]
    [InlineData(-1e-5f, 0)]
    [InlineData(2e-5f, 1)]
    [InlineData(-2e-5f, -1)]
    [InlineData(0.99999f, 32767)]
    [InlineData(0.99997f, 32766)]
    public void Write_pcm16_clamps_scales_and_rounds(float sample, int expected)
    {
        //Act
        byte[] file = WaveFile.Write(new[] { sample }, 24000, 1, WaveSampleFormat.Pcm16);

        //Assert
        file.Should().HaveCount(46);
        ((int)BinaryPrimitives.ReadInt16LittleEndian(file.AsSpan(44))).Should().Be(expected);
    }

    /// <summary>A float file keeps every sample's bits, out-of-range values and NaN included.</summary>
    [Fact]
    public void Write_float32_keeps_every_sample_exactly()
    {
        //Arrange
        float[] samples = { 1.5f, -3f, float.NaN, float.Epsilon, -0f, 0.123456789f, float.PositiveInfinity };

        //Act
        byte[] file = WaveFile.Write(samples, 48000, 1, WaveSampleFormat.Float32);

        //Assert
        file.Should().HaveCount(58 + (samples.Length * 4));
        for (int i = 0; i < samples.Length; i++)
        {
            BinaryPrimitives.ReadInt32LittleEndian(file.AsSpan(58 + (i * 4)))
                .Should().Be(BitConverter.SingleToInt32Bits(samples[i]));
        }
    }

    /// <summary>No samples is a valid file: the header alone, with a data chunk of nought bytes.</summary>
    [Fact]
    public void Write_of_no_samples_is_the_header_alone()
    {
        //Act
        byte[] pcm = WaveFile.Write(ReadOnlySpan<float>.Empty, 24000, 1, WaveSampleFormat.Pcm16);
        byte[] floats = WaveFile.Write(Array.Empty<float>(), 48000, 1, WaveSampleFormat.Float32);

        //Assert
        pcm.Should().HaveCount(44);
        BinaryPrimitives.ReadUInt32LittleEndian(pcm.AsSpan(4)).Should().Be(36u);
        BinaryPrimitives.ReadUInt32LittleEndian(pcm.AsSpan(40)).Should().Be(0u);
        floats.Should().HaveCount(58);
        BinaryPrimitives.ReadUInt32LittleEndian(floats.AsSpan(4)).Should().Be(50u);
        BinaryPrimitives.ReadUInt32LittleEndian(floats.AsSpan(46)).Should().Be(0u);
        BinaryPrimitives.ReadUInt32LittleEndian(floats.AsSpan(54)).Should().Be(0u);
    }

    /// <summary>
    /// Stereo samples are written interleaved as given, and the header counts two channels, four bytes a
    /// frame and twice the bytes a second.
    /// </summary>
    [Fact]
    public void Write_stereo_interleaves_the_channels()
    {
        //Arrange
        byte[] expected =
        {
            0x52, 0x49, 0x46, 0x46, 0x2C, 0x00, 0x00, 0x00, 0x57, 0x41, 0x56, 0x45, // RIFF, 44, WAVE
            0x66, 0x6D, 0x74, 0x20, 0x10, 0x00, 0x00, 0x00, // "fmt ", 16
            0x01, 0x00, 0x02, 0x00, // PCM, two channels
            0xC0, 0x5D, 0x00, 0x00, // 24,000 frames a second
            0x00, 0x77, 0x01, 0x00, // 96,000 bytes a second
            0x04, 0x00, 0x10, 0x00, // four bytes a frame, sixteen bits a sample
            0x64, 0x61, 0x74, 0x61, 0x08, 0x00, 0x00, 0x00, // "data", 8
            0x00, 0x40, 0x00, 0xC0, // frame 0: left 0.5, right -0.5
            0xFF, 0x7F, 0x01, 0x80, // frame 1: left 1, right -1
        };

        //Act
        byte[] pcm = WaveFile.Write(new[] { 0.5f, -0.5f, 1f, -1f }, 24000, 2, WaveSampleFormat.Pcm16);
        byte[] floats = WaveFile.Write(new[] { 0.5f, -0.5f, 1f, -1f }, 24000, 2, WaveSampleFormat.Float32);

        //Assert
        pcm.Should().Equal(expected);
        BinaryPrimitives.ReadUInt16LittleEndian(floats.AsSpan(22)).Should().Be((ushort)2);
        BinaryPrimitives.ReadUInt32LittleEndian(floats.AsSpan(28)).Should().Be(192000u);
        BinaryPrimitives.ReadUInt16LittleEndian(floats.AsSpan(32)).Should().Be((ushort)8);
        BinaryPrimitives.ReadUInt32LittleEndian(floats.AsSpan(46)).Should().Be(2u);
        BinaryPrimitives.ReadUInt32LittleEndian(floats.AsSpan(54)).Should().Be(16u);
    }

    /// <summary>Interleaved samples that are not a whole number of frames are refused.</summary>
    [Fact]
    public void Write_of_a_partial_frame_is_refused()
    {
        //Act
        Action act = () => WaveFile.Write(new float[3], 24000, 2, WaveSampleFormat.Pcm16);

        //Assert
        act.Should().Throw<ArgumentException>().Which.Message.Should().Contain("multiple");
    }

    /// <summary>A channel count, sample rate or format a WAV file cannot describe is refused.</summary>
    /// <param name="sampleRate">The sample rate.</param>
    /// <param name="channels">The channels.</param>
    /// <param name="format">The format, as its number.</param>
    /// <param name="parameter">The parameter the refusal names.</param>
    [Theory]
    [InlineData(24000, 0, 0, "channels")]
    [InlineData(24000, -1, 0, "channels")]
    [InlineData(24000, 32768, 0, "channels")]
    [InlineData(24000, 16384, 1, "channels")]
    [InlineData(0, 1, 0, "sampleRate")]
    [InlineData(-48000, 1, 1, "sampleRate")]
    [InlineData(int.MaxValue, 2, 0, "sampleRate")]
    [InlineData(24000, 1, 7, "format")]
    public void Write_with_an_impossible_header_is_refused(int sampleRate, int channels, int format, string parameter)
    {
        //Act
        Action act = () => WaveFile.Write(Array.Empty<float>(), sampleRate, channels, (WaveSampleFormat)format);

        //Assert
        act.Should().Throw<ArgumentOutOfRangeException>().Which.ParamName.Should().Be(parameter);
    }

    /// <summary>Writing to a stream gives the same bytes as writing to memory, across several blocks.</summary>
    /// <param name="format">The format.</param>
    [Theory]
    [InlineData(WaveSampleFormat.Pcm16)]
    [InlineData(WaveSampleFormat.Float32)]
    public async Task WriteAsync_to_a_stream_writes_what_Write_does(WaveSampleFormat format)
    {
        //Arrange
        float[] samples = Tone(40001);
        using var stream = new MemoryStream();
        stream.WriteByte(0x7E);

        //Act
        await WaveFile.WriteAsync(stream, samples, 24000, 1, format, TestContext.Current.CancellationToken);

        //Assert
        byte[] expected = WaveFile.Write(samples, 24000, 1, format);
        stream.ToArray().AsSpan(1).SequenceEqual(expected).Should().BeTrue();
        stream.CanWrite.Should().BeTrue();
    }

    /// <summary>Writing to a file gives the same bytes as writing to memory, and replaces what was there.</summary>
    [Fact]
    public async Task WriteAsync_to_a_file_writes_what_Write_does()
    {
        //Arrange
        using var scratch = new TempScratchDirectory();
        string path = scratch.Combine("speech.wav");
        await File.WriteAllTextAsync(path, new string('x', 500000), TestContext.Current.CancellationToken);
        float[] samples = Tone(24000);

        //Act
        await WaveFile.WriteAsync(path, samples, 24000, 1, WaveSampleFormat.Pcm16, TestContext.Current.CancellationToken);

        //Assert
        (await File.ReadAllBytesAsync(path, TestContext.Current.CancellationToken))
            .Should().Equal(WaveFile.Write(samples, 24000, 1, WaveSampleFormat.Pcm16));
    }

    /// <summary>A refused call opens nothing, so a file already at the path is left as it was.</summary>
    [Fact]
    public async Task WriteAsync_to_a_file_that_is_refused_leaves_the_existing_file()
    {
        //Arrange
        using var scratch = new TempScratchDirectory();
        string path = scratch.Combine("keep.wav");
        await File.WriteAllTextAsync(path, "keep", TestContext.Current.CancellationToken);

        //Act
        Func<Task> act = async () => await WaveFile.WriteAsync(
            path, new float[3], 24000, 2, WaveSampleFormat.Pcm16, TestContext.Current.CancellationToken);

        //Assert
        await act.Should().ThrowAsync<ArgumentException>();
        (await File.ReadAllTextAsync(path, TestContext.Current.CancellationToken)).Should().Be("keep");
    }

    /// <summary>A cancelled write leaves no half-written file behind.</summary>
    [Fact]
    public async Task WriteAsync_to_a_file_that_is_cancelled_removes_it()
    {
        //Arrange
        using var scratch = new TempScratchDirectory();
        string path = scratch.Combine("cancelled.wav");
        using var cancellation = new CancellationTokenSource();
        cancellation.Cancel();

        //Act
        Func<Task> act = async () => await WaveFile.WriteAsync(
            path, Tone(1000), 24000, 1, WaveSampleFormat.Float32, cancellation.Token);

        //Assert
        await act.Should().ThrowAsync<OperationCanceledException>();
        File.Exists(path).Should().BeFalse();
    }

    /// <summary>A missing path or stream, or a stream that cannot be written, is refused.</summary>
    [Fact]
    public async Task WriteAsync_without_somewhere_to_write_is_refused()
    {
        //Arrange
        using var readOnly = new MemoryStream(new byte[16], false);

        //Act
        Func<Task> noPath = async () => await WaveFile.WriteAsync(
            " ", new float[1], 24000, 1, WaveSampleFormat.Pcm16, TestContext.Current.CancellationToken);
        Func<Task> noStream = async () => await WaveFile.WriteAsync(
            (Stream)null, new float[1], 24000, 1, WaveSampleFormat.Pcm16, TestContext.Current.CancellationToken);
        Func<Task> unwritable = async () => await WaveFile.WriteAsync(
            readOnly, new float[1], 24000, 1, WaveSampleFormat.Pcm16, TestContext.Current.CancellationToken);

        //Assert
        (await noPath.Should().ThrowAsync<ArgumentException>()).Which.ParamName.Should().Be("path");
        (await noStream.Should().ThrowAsync<ArgumentNullException>()).Which.ParamName.Should().Be("stream");
        (await unwritable.Should().ThrowAsync<ArgumentException>()).Which.ParamName.Should().Be("stream");
    }

    /// <summary>What was written reads back: a float file exactly, a 16-bit one to within half a step.</summary>
    /// <param name="format">The format.</param>
    /// <param name="sampleRate">The sample rate.</param>
    /// <param name="channels">The channels.</param>
    [Theory]
    [InlineData(WaveSampleFormat.Float32, 48000, 1)]
    [InlineData(WaveSampleFormat.Pcm16, 24000, 1)]
    [InlineData(WaveSampleFormat.Pcm16, 44100, 2)]
    public void Write_reads_back(WaveSampleFormat format, int sampleRate, int channels)
    {
        //Arrange
        float[] samples = Tone(4800 * channels);

        //Act
        WaveFileContents contents = WaveFileReader.Read(WaveFile.Write(samples, sampleRate, channels, format));

        //Assert
        contents.Format.Should().Be(format);
        contents.SampleRate.Should().Be(sampleRate);
        contents.Channels.Should().Be(channels);
        contents.FactFrames.Should().Be(format == WaveSampleFormat.Float32 ? 4800 : -1);
        contents.Samples.Should().HaveCount(samples.Length);
        for (int i = 0; i < samples.Length; i++)
        {
            Math.Abs(contents.Samples[i] - samples[i]).Should().BeLessThanOrEqualTo(
                format == WaveSampleFormat.Float32 ? 0f : 0.5f / 32767f + 1e-7f);
        }
    }

    private static float[] Tone(int count)
    {
        var samples = new float[count];
        for (int i = 0; i < count; i++) samples[i] = 0.8f * MathF.Sin(i * 0.0571f);
        return samples;
    }
}
