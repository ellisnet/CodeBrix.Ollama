using System;
using SilverAssertions;
using Xunit;

namespace CodeBrix.Ollama.ModelRunner.Tests;

/// <summary>
/// The internal WAV reader: a file with a chunk it does not use, of odd length and so padded, and the files it
/// must refuse.
/// </summary>
public sealed class WaveFileReaderTests
{
    /// <summary>
    /// A chunk the reader does not use is skipped, padding byte and all, and the samples after it are read.
    /// </summary>
    [Fact]
    public void Read_skips_a_padded_chunk_it_does_not_use()
    {
        //Arrange
        byte[] file =
        {
            0x52, 0x49, 0x46, 0x46, 0x34, 0x00, 0x00, 0x00, 0x57, 0x41, 0x56, 0x45, // RIFF, 52, WAVE
            0x66, 0x6D, 0x74, 0x20, 0x10, 0x00, 0x00, 0x00, // "fmt ", 16
            0x01, 0x00, 0x01, 0x00, 0x80, 0x3E, 0x00, 0x00, // PCM, mono, 16,000 frames a second
            0x00, 0x7D, 0x00, 0x00, 0x02, 0x00, 0x10, 0x00, // 32,000 bytes a second, 2 a frame, 16 bits
            0x4C, 0x49, 0x53, 0x54, 0x03, 0x00, 0x00, 0x00, // "LIST", three bytes
            0x61, 0x62, 0x63, 0x00, // "abc" and its padding byte
            0x64, 0x61, 0x74, 0x61, 0x04, 0x00, 0x00, 0x00, // "data", four bytes
            0xFF, 0x7F, 0x01, 0x80, // 32,767 and -32,767
        };

        //Act
        WaveFileContents contents = WaveFileReader.Read(file);

        //Assert
        contents.Format.Should().Be(WaveSampleFormat.Pcm16);
        contents.SampleRate.Should().Be(16000);
        contents.Channels.Should().Be(1);
        contents.Samples.Should().Equal(1f, -1f);
    }

    /// <summary>A file that is not a WAV file of one of the two formats, or is cut short, is refused.</summary>
    /// <param name="damage">What is wrong with the file.</param>
    /// <param name="expected">Text the refusal has to carry.</param>
    [Theory]
    [InlineData("not_riff", "RIFF")]
    [InlineData("cut_short", "cut short")]
    [InlineData("eight_bit", "format 1 at 8 bits")]
    [InlineData("no_data", "no data chunk")]
    public void Read_refuses_what_it_cannot_read(string damage, string expected)
    {
        //Arrange
        byte[] file = WaveFile.Write(new[] { 0.5f, -0.5f }, 24000, 1, WaveSampleFormat.Pcm16);
        switch (damage)
        {
            case "not_riff":
                file[0] = (byte)'X';
                break;
            case "cut_short":
                Array.Resize(ref file, file.Length - 1);
                break;
            case "eight_bit":
                file[34] = 8;
                break;
            default:
                file[36] = (byte)'x';
                break;
        }

        //Act
        Action act = () => WaveFileReader.Read(file);

        //Assert
        act.Should().Throw<ArgumentException>().Which.Message.Should().Contain(expected);
    }
}
