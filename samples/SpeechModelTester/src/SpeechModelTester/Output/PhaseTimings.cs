using System;

namespace SpeechModelTester.Output;

/// <summary>How long each phase of a run took.</summary>
internal sealed class PhaseTimings
{
    /// <summary>Gets or sets how long making sure the model was in the store took, downloads included.</summary>
    public TimeSpan Acquire { get; set; }

    /// <summary>Gets or sets how long the one-time setup took, or how long it took to see it was already done.</summary>
    public TimeSpan Setup { get; set; }

    /// <summary>Gets or sets how long loading the model took.</summary>
    public TimeSpan Load { get; set; }

    /// <summary>Gets or sets how long generating the speech took.</summary>
    public TimeSpan Generate { get; set; }

    /// <summary>Gets or sets how long writing the WAV file took.</summary>
    public TimeSpan Write { get; set; }

    /// <summary>Gets the time of every phase together.</summary>
    public TimeSpan Total
    {
        get { return Acquire + Setup + Load + Generate + Write; }
    }
}
