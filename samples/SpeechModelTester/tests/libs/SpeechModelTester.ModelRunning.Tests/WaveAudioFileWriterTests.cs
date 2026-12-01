using System;
using System.Buffers.Binary;
using System.IO;
using System.Text;
using System.Threading.Tasks;
using CodeBrix.Ollama.ModelRunner;
using SilverAssertions;
using Xunit;

namespace SpeechModelTester.ModelRunning.Tests;

/// <summary>
/// WAV files written with ModelRunner's own writer, read back byte by byte: 16-bit PCM rounded and clamped,
/// 32-bit float exactly as generated, an existing file replaced, and a folder that does not exist a write
/// failure that leaves nothing behind.
/// </summary>
public sealed class WaveAudioFileWriterTests : IDisposable
{
    private static readonly float[] Samples = { 0.5f, -0.25f, 0f, 1f, 1.5f, -2f };

    private readonly string _folder = Path.Combine(
        Path.GetTempPath(), "SpeechModelTester-wav-" + Guid.NewGuid().ToString("N"));

    /// <summary>Creates the test's own folder.</summary>
    public WaveAudioFileWriterTests()
    {
        Directory.CreateDirectory(_folder);
    }

    /// <summary>Deletes the test's own folder.</summary>
    public void Dispose()
    {
        try
        {
            Directory.Delete(_folder, true);
        }
        catch (IOException)
        {
        }
    }

    /// <summary>
    /// pcm16 is WAVE_FORMAT_PCM at 16 bits: each sample clamped to [-1, 1], times 32,767, rounded with a tie
    /// away from zero. The size returned is the file's.
    /// </summary>
    [Fact]
    public async Task WriteAsync_writes_16_bit_pcm()
    {
        //Arrange
        string path = Path.Combine(_folder, "pcm16.wav");
        var audio = new SpeechResult(Samples, 24_000, 1, null);

        //Act
        long size = await new WaveAudioFileWriter().WriteAsync(path, audio, AudioSampleFormat.Pcm16, TestContext.Current.CancellationToken);

        //Assert
        byte[] bytes = File.ReadAllBytes(path);
        size.Should().Be(bytes.LongLength);
        Encoding.ASCII.GetString(bytes, 0, 4).Should().Be("RIFF");
        Encoding.ASCII.GetString(bytes, 8, 4).Should().Be("WAVE");
        ReadOnlySpan<byte> format = Chunk(bytes, "fmt ");
        BinaryPrimitives.ReadUInt16LittleEndian(format).Should().Be((ushort)1);
        BinaryPrimitives.ReadUInt16LittleEndian(format.Slice(2)).Should().Be((ushort)1);
        BinaryPrimitives.ReadUInt32LittleEndian(format.Slice(4)).Should().Be(24_000u);
        BinaryPrimitives.ReadUInt16LittleEndian(format.Slice(14)).Should().Be((ushort)16);

        ReadOnlySpan<byte> data = Chunk(bytes, "data");
        data.Length.Should().Be(Samples.Length * 2);
        short[] values = new short[Samples.Length];
        for (int index = 0; index < values.Length; index++)
        {
            values[index] = BinaryPrimitives.ReadInt16LittleEndian(data.Slice(index * 2));
        }
        values.Should().Equal(16384, -8192, 0, 32767, 32767, -32767);
    }

    /// <summary>float32 is WAVE_FORMAT_IEEE_FLOAT at 32 bits, every sample exactly as generated, out-of-range ones included.</summary>
    [Fact]
    public async Task WriteAsync_writes_32_bit_float_exactly()
    {
        //Arrange
        string path = Path.Combine(_folder, "float32.wav");
        var audio = new SpeechResult(Samples, 48_000, 2, null);

        //Act
        long size = await new WaveAudioFileWriter().WriteAsync(path, audio, AudioSampleFormat.Float32, TestContext.Current.CancellationToken);

        //Assert
        byte[] bytes = File.ReadAllBytes(path);
        size.Should().Be(bytes.LongLength);
        ReadOnlySpan<byte> format = Chunk(bytes, "fmt ");
        BinaryPrimitives.ReadUInt16LittleEndian(format).Should().Be((ushort)3);
        BinaryPrimitives.ReadUInt16LittleEndian(format.Slice(2)).Should().Be((ushort)2);
        BinaryPrimitives.ReadUInt32LittleEndian(format.Slice(4)).Should().Be(48_000u);
        BinaryPrimitives.ReadUInt16LittleEndian(format.Slice(14)).Should().Be((ushort)32);

        ReadOnlySpan<byte> data = Chunk(bytes, "data");
        float[] values = new float[data.Length / 4];
        for (int index = 0; index < values.Length; index++)
        {
            values[index] = BinaryPrimitives.ReadSingleLittleEndian(data.Slice(index * 4));
        }
        values.Should().Equal(Samples);
    }

    /// <summary>An existing file is replaced, not appended to.</summary>
    [Fact]
    public async Task WriteAsync_replaces_an_existing_file()
    {
        //Arrange
        string path = Path.Combine(_folder, "again.wav");
        File.WriteAllBytes(path, new byte[10_000]);
        var audio = new SpeechResult(Samples, 24_000, 1, null);

        //Act
        long size = await new WaveAudioFileWriter().WriteAsync(path, audio, AudioSampleFormat.Pcm16, TestContext.Current.CancellationToken);

        //Assert
        size.Should().BeLessThan(10_000L);
        new FileInfo(path).Length.Should().Be(size);
    }

    /// <summary>A folder that does not exist is a write failure that names the file, and no file appears.</summary>
    [Fact]
    public async Task WriteAsync_reports_a_file_it_cannot_write()
    {
        //Arrange
        string path = Path.Combine(_folder, "missing", "out.wav");
        var audio = new SpeechResult(Samples, 24_000, 1, null);

        //Act
        Func<Task> act = () => new WaveAudioFileWriter().WriteAsync(path, audio, AudioSampleFormat.Pcm16, TestContext.Current.CancellationToken);

        //Assert
        SpeechRunningException thrown = (await act.Should().ThrowAsync<SpeechRunningException>()).Which;
        thrown.Failure.Should().Be(SpeechRunningFailure.WriteFailed);
        thrown.Message.Should().StartWith("the WAV file " + path + " could not be written: ");
        File.Exists(path).Should().BeFalse();
    }

    /// <summary>The application's two formats are ModelRunner's two; anything else is a mistake in the program.</summary>
    [Fact]
    public void ToWaveSampleFormat_maps_each_format()
    {
        //Act
        Action undefined = () => WaveAudioFileWriter.ToWaveSampleFormat((AudioSampleFormat)7);

        //Assert
        WaveAudioFileWriter.ToWaveSampleFormat(AudioSampleFormat.Pcm16).Should().Be(WaveSampleFormat.Pcm16);
        WaveAudioFileWriter.ToWaveSampleFormat(AudioSampleFormat.Float32).Should().Be(WaveSampleFormat.Float32);
        undefined.Should().Throw<ArgumentOutOfRangeException>();
    }

    /// <summary>
    /// The body of a RIFF chunk.
    /// </summary>
    /// <param name="file">The whole file.</param>
    /// <param name="id">The chunk's four-character identifier.</param>
    /// <returns>The chunk's bytes, without its header.</returns>
    private static ReadOnlySpan<byte> Chunk(byte[] file, string id)
    {
        int offset = 12;
        while (offset + 8 <= file.Length)
        {
            string found = Encoding.ASCII.GetString(file, offset, 4);
            int size = (int)BinaryPrimitives.ReadUInt32LittleEndian(file.AsSpan(offset + 4));
            if (found == id)
            {
                return file.AsSpan(offset + 8, size);
            }
            offset += 8 + size + (size & 1);
        }

        throw new InvalidDataException("The file has no '" + id + "' chunk.");
    }
}
