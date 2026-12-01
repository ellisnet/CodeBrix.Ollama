using System;
using System.Globalization;

namespace SpeechModelTester.Output;

/// <summary>
/// Sizes, durations, rates and percentages as a person reads them, the same on every machine: invariant
/// culture, decimal units (1 KB = 1,000 bytes, as the Hugging Face Hub shows sizes).
/// </summary>
internal static class HumanFormat
{
    private static readonly string[] ByteUnits = { "bytes", "KB", "MB", "GB", "TB" };

    /// <summary>
    /// A size in bytes.
    /// </summary>
    /// <param name="bytes">The size.</param>
    /// <returns>For example "512 bytes", "58.3 KB" or "6.66 GB".</returns>
    public static string Bytes(long bytes)
    {
        if (bytes < 1000L)
        {
            return bytes.ToString(CultureInfo.InvariantCulture) + " bytes";
        }

        // A value that would round to 1000 moves up a unit, so nothing prints as "1000 KB".
        double value = bytes;
        int unit = 0;
        while (value >= 999.5d && unit < ByteUnits.Length - 1)
        {
            value /= 1000d;
            unit++;
        }

        // Three significant figures.
        string text = value.ToString(value < 9.995d ? "0.00" : value < 99.95d ? "0.0" : "0", CultureInfo.InvariantCulture);
        return text + " " + ByteUnits[unit];
    }

    /// <summary>
    /// A rate in bytes per second.
    /// </summary>
    /// <param name="bytes">How many bytes.</param>
    /// <param name="elapsed">In how long.</param>
    /// <returns>For example "45.2 MB/s"; "-" when no time has passed.</returns>
    public static string Rate(long bytes, TimeSpan elapsed)
    {
        if (elapsed <= TimeSpan.Zero)
        {
            return "-";
        }

        return Bytes((long)(bytes / elapsed.TotalSeconds)) + "/s";
    }

    /// <summary>
    /// A duration: hundredths of a second below a minute, then minutes and seconds, then hours and minutes.
    /// </summary>
    /// <param name="duration">The duration; a negative one reads as zero.</param>
    /// <returns>For example "0.12 s", "3 min 12 s" or "1 h 02 min".</returns>
    public static string Duration(TimeSpan duration)
    {
        if (duration < TimeSpan.Zero)
        {
            duration = TimeSpan.Zero;
        }

        if (duration.TotalSeconds < 59.995d)
        {
            return duration.TotalSeconds.ToString("0.00", CultureInfo.InvariantCulture) + " s";
        }

        long totalSeconds = (long)Math.Round(duration.TotalSeconds, MidpointRounding.AwayFromZero);
        if (totalSeconds < 3600L)
        {
            return (totalSeconds / 60L).ToString(CultureInfo.InvariantCulture) + " min "
                + (totalSeconds % 60L).ToString("00", CultureInfo.InvariantCulture) + " s";
        }

        long totalMinutes = totalSeconds / 60L;
        return (totalMinutes / 60L).ToString(CultureInfo.InvariantCulture) + " h "
            + (totalMinutes % 60L).ToString("00", CultureInfo.InvariantCulture) + " min";
    }

    /// <summary>
    /// A percentage with one decimal.
    /// </summary>
    /// <param name="percent">The percentage, 0 to 100.</param>
    /// <returns>For example "12.3%".</returns>
    public static string Percent(double percent)
    {
        return Math.Clamp(percent, 0d, 100d).ToString("0.0", CultureInfo.InvariantCulture) + "%";
    }

    /// <summary>
    /// A whole number with thousands separators.
    /// </summary>
    /// <param name="value">The number.</param>
    /// <returns>For example "24,000".</returns>
    public static string Number(long value)
    {
        return value.ToString("N0", CultureInfo.InvariantCulture);
    }
}
