using System;
using SilverAssertions;
using Xunit;

namespace CodeBrix.Ollama.ModelRunner.Tests;

/// <summary>
/// The RIFF arithmetic of the WAV writer: chunk lengths with their padding, the RIFF size field, and the
/// 4 GiB limit, which is checked here on counts far too large to allocate.
/// </summary>
public sealed class WaveFileWriterTests
{
    /// <summary>A chunk is its name, its length field, its payload, and one byte of padding after an odd payload.</summary>
    /// <param name="payload">The payload's length.</param>
    /// <param name="expected">The chunk's length in the file.</param>
    [Theory]
    [InlineData(0L, 8L)]
    [InlineData(1L, 10L)]
    [InlineData(3L, 12L)]
    [InlineData(4L, 12L)]
    [InlineData(16L, 24L)]
    [InlineData(18L, 26L)]
    [InlineData(4294967295L, 4294967304L)]
    public void ChunkLength_pads_an_odd_payload(long payload, long expected) =>
        WaveFileWriter.ChunkLength(payload).Should().Be(expected);

    /// <summary>The RIFF size is everything after its own field: WAVE, the format chunk, any fact chunk and the data.</summary>
    /// <param name="samples">How many samples.</param>
    /// <param name="format">The format.</param>
    /// <param name="expected">The RIFF size.</param>
    [Theory]
    [InlineData(0L, WaveSampleFormat.Pcm16, 36L)]
    [InlineData(3L, WaveSampleFormat.Pcm16, 42L)]
    [InlineData(24000L, WaveSampleFormat.Pcm16, 48036L)]
    [InlineData(0L, WaveSampleFormat.Float32, 50L)]
    [InlineData(3L, WaveSampleFormat.Float32, 62L)]
    [InlineData(48000L, WaveSampleFormat.Float32, 192050L)]
    public void RiffSize_counts_every_chunk(long samples, WaveSampleFormat format, long expected)
    {
        //Act
        long riff = WaveFileWriter.RiffSize(samples, format);

        //Assert
        riff.Should().Be(expected);
        WaveFileWriter.FileLength(samples, format).Should().Be(expected + 8);
    }

    /// <summary>
    /// The largest count whose RIFF size still fits the 32-bit field is accepted and the next one is refused,
    /// in both formats.
    /// </summary>
    /// <param name="format">The format.</param>
    /// <param name="largest">The most samples a file of that format can hold.</param>
    [Theory]
    [InlineData(WaveSampleFormat.Pcm16, 2147483629L)]
    [InlineData(WaveSampleFormat.Float32, 1073741811L)]
    public void Validate_refuses_more_than_a_riff_file_can_hold(WaveSampleFormat format, long largest)
    {
        //Arrange
        Action fits = () => WaveFileWriter.Validate(largest, 24000, 1, format);
        Action over = () => WaveFileWriter.Validate(largest + 1, 24000, 1, format);

        //Act and assert
        WaveFileWriter.RiffSize(largest, format).Should().BeLessThanOrEqualTo(uint.MaxValue);
        fits.Should().NotThrow();
        over.Should().Throw<ArgumentException>().Which.Message.Should().Contain("4 GiB");
    }

    /// <summary>The header of a file is everything before its first sample, 44 bytes or 58.</summary>
    /// <param name="format">The format.</param>
    /// <param name="expected">The header's length.</param>
    [Theory]
    [InlineData(WaveSampleFormat.Pcm16, 44)]
    [InlineData(WaveSampleFormat.Float32, 58)]
    public void Header_is_everything_before_the_samples(WaveSampleFormat format, int expected) =>
        WaveFileWriter.Header(10, 24000, 1, format).Should().HaveCount(expected);
}
