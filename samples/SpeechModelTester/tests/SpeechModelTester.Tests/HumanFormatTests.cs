using System;
using SilverAssertions;
using SpeechModelTester.Output;
using Xunit;

namespace SpeechModelTester.Tests;

/// <summary>Sizes, durations, rates and percentages as the console prints them, the same on every machine.</summary>
public class HumanFormatTests
{
    /// <summary>Sizes use decimal units and three significant figures, as the Hub shows them.</summary>
    [Theory]
    [InlineData(0L, "0 bytes")]
    [InlineData(999L, "999 bytes")]
    [InlineData(1_000L, "1.00 KB")]
    [InlineData(58_339L, "58.3 KB")]
    [InlineData(79_492_441L, "79.5 MB")]
    [InlineData(999_999_999L, "1.00 GB")]
    [InlineData(6_658_527_228L, "6.66 GB")]
    [InlineData(4_520_163_832L, "4.52 GB")]
    [InlineData(123_456_789_012L, "123 GB")]
    public void Bytes_uses_decimal_units(long bytes, string expected) =>
        HumanFormat.Bytes(bytes).Should().Be(expected);

    /// <summary>Durations are hundredths of a second below a minute, then minutes and seconds, then hours.</summary>
    [Theory]
    [InlineData(0d, "0.00 s")]
    [InlineData(0.123d, "0.12 s")]
    [InlineData(59.99d, "59.99 s")]
    [InlineData(59.999d, "1 min 00 s")]
    [InlineData(192.4d, "3 min 12 s")]
    [InlineData(3_723d, "1 h 02 min")]
    [InlineData(-5d, "0.00 s")]
    public void Duration_reads_naturally_at_every_scale(double seconds, string expected) =>
        HumanFormat.Duration(TimeSpan.FromSeconds(seconds)).Should().Be(expected);

    /// <summary>A rate is bytes per second, and nothing when no time has passed.</summary>
    [Fact]
    public void Rate_is_bytes_per_second()
    {
        //Assert
        HumanFormat.Rate(90_000_000L, TimeSpan.FromSeconds(2)).Should().Be("45.0 MB/s");
        HumanFormat.Rate(90_000_000L, TimeSpan.Zero).Should().Be("-");
    }

    /// <summary>A percentage has one decimal and stays between nought and a hundred.</summary>
    [Theory]
    [InlineData(12.34d, "12.3%")]
    [InlineData(100d, "100.0%")]
    [InlineData(140d, "100.0%")]
    [InlineData(-3d, "0.0%")]
    public void Percent_has_one_decimal_and_is_clamped(double percent, string expected) =>
        HumanFormat.Percent(percent).Should().Be(expected);

    /// <summary>A whole number has thousands separators whatever the machine's culture.</summary>
    [Fact]
    public void Number_has_thousands_separators() =>
        HumanFormat.Number(24_000L).Should().Be("24,000");
}
