using System;

namespace SpeechModelTester.ModelManagement;

/// <summary>
/// One report from the one-time setup: which step is running, what the store says it is doing, and how
/// far it has come when that is known.
/// </summary>
public sealed class SetupProgress
{
    /// <summary>
    /// Records one report.
    /// </summary>
    /// <param name="step">The step, for example "converting maya1 to GGUF".</param>
    /// <param name="status">
    /// What the step is doing, usually the store's own status such as "writing gguf", or
    /// <see langword="null"/>.
    /// </param>
    /// <param name="completedBytes">How much of the step is done, or zero when not known.</param>
    /// <param name="totalBytes">How much there is to do, or zero when not known.</param>
    /// <exception cref="ArgumentException">The step is blank.</exception>
    public SetupProgress(string step, string status, long completedBytes, long totalBytes)
    {
        if (string.IsNullOrWhiteSpace(step))
        {
            throw new ArgumentException("A step is required.", nameof(step));
        }

        Step = step;
        Status = status;
        CompletedBytes = completedBytes;
        TotalBytes = totalBytes;
    }

    /// <summary>Gets the step.</summary>
    public string Step { get; }

    /// <summary>Gets what the step is doing, or <see langword="null"/>.</summary>
    public string Status { get; }

    /// <summary>Gets how much of the step is done, or zero when not known.</summary>
    public long CompletedBytes { get; }

    /// <summary>Gets how much there is to do, or zero when not known.</summary>
    public long TotalBytes { get; }

    /// <summary>Gets the completed fraction in the range 0 to 100, or 0 when the total is not known.</summary>
    public double Percent
    {
        get { return TotalBytes > 0L ? Math.Min(100d, 100d * CompletedBytes / TotalBytes) : 0d; }
    }

    /// <summary>The step and the status, for a log line or a test failure.</summary>
    /// <returns>A one-line description.</returns>
    public override string ToString()
    {
        return Status == null ? Step : Step + ": " + Status;
    }
}
