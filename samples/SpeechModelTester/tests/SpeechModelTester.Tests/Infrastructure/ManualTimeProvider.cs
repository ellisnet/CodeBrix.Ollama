using System;

namespace SpeechModelTester.Tests;

/// <summary>
/// A clock that moves only when a test moves it, so that phase timings and throttled progress lines come
/// out the same on every run.
/// </summary>
internal sealed class ManualTimeProvider : TimeProvider
{
    private static readonly DateTimeOffset Start = new DateTimeOffset(2026, 11, 30, 12, 0, 0, TimeSpan.Zero);

    private long _ticks;

    /// <inheritdoc />
    public override long TimestampFrequency
    {
        get { return TimeSpan.TicksPerSecond; }
    }

    /// <inheritdoc />
    public override long GetTimestamp()
    {
        return _ticks;
    }

    /// <inheritdoc />
    public override DateTimeOffset GetUtcNow()
    {
        return Start + TimeSpan.FromTicks(_ticks);
    }

    /// <summary>
    /// Moves the clock forwards.
    /// </summary>
    /// <param name="duration">How far.</param>
    public void Advance(TimeSpan duration)
    {
        _ticks += duration.Ticks;
    }
}
