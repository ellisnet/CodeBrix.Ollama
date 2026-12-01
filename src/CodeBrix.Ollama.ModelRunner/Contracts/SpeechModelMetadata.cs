using System;
using System.Collections.Generic;

namespace CodeBrix.Ollama.ModelRunner;

/// <summary>
/// What a loaded speech model says about itself: which model it is, the shape of the audio it writes, and
/// what a <see cref="SpeechRequest"/> may ask of it.
/// </summary>
public sealed class SpeechModelMetadata
{
    /// <summary>Creates the description.</summary>
    /// <param name="kind">The model's kind, a short lower-case name such as <c>maya1</c>.</param>
    /// <param name="sampleRate">The sample frames per second of everything it writes.</param>
    /// <param name="channels">How many channels it writes; 1 for mono.</param>
    /// <param name="acceptsVoiceDescription">Whether it takes a free-text description of the voice.</param>
    /// <param name="languages">
    /// The languages it accepts, as BCP-47 primary language subtags such as <c>en</c>; empty when it takes
    /// no language at all.
    /// </param>
    /// <param name="inlineTags">The tags it recognises inside the text, such as <c>&lt;laugh&gt;</c>; empty when it has none.</param>
    /// <exception cref="ArgumentException"><paramref name="kind"/> is not set.</exception>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="sampleRate"/> or <paramref name="channels"/> is below one.</exception>
    public SpeechModelMetadata(
        string kind,
        int sampleRate,
        int channels,
        bool acceptsVoiceDescription,
        IReadOnlyList<string> languages,
        IReadOnlyList<string> inlineTags)
    {
        if (string.IsNullOrWhiteSpace(kind)) throw new ArgumentException("A model kind is required.", nameof(kind));
        if (sampleRate < 1) throw new ArgumentOutOfRangeException(nameof(sampleRate), sampleRate, "A sample rate is at least one.");
        if (channels < 1) throw new ArgumentOutOfRangeException(nameof(channels), channels, "There is at least one channel.");

        Kind = kind;
        SampleRate = sampleRate;
        Channels = channels;
        AcceptsVoiceDescription = acceptsVoiceDescription;
        Languages = Array.AsReadOnly(Copy(languages));
        InlineTags = Array.AsReadOnly(Copy(inlineTags));
    }

    /// <summary>The model's kind: a short lower-case name, such as <c>maya1</c>, that says which driver is running.</summary>
    public string Kind { get; }

    /// <summary>The sample frames per second of every <see cref="SpeechResult"/> the model returns.</summary>
    public int SampleRate { get; }

    /// <summary>How many channels every <see cref="SpeechResult"/> carries; 1 for mono.</summary>
    public int Channels { get; }

    /// <summary>
    /// Whether the model takes <see cref="SpeechRequest.VoiceDescription"/>: a free-text description of the
    /// speaker - age, accent, pitch, timbre, pacing, emotion - rather than a fixed voice.
    /// </summary>
    public bool AcceptsVoiceDescription { get; }

    /// <summary>
    /// The languages <see cref="SpeechRequest.Language"/> may name, as BCP-47 primary language subtags such as
    /// <c>en</c>. A request's language is compared by its primary subtag, so <c>en-GB</c> matches <c>en</c>.
    /// Empty when the model takes no language, in which case a request must leave it unset.
    /// </summary>
    public IReadOnlyList<string> Languages { get; }

    /// <summary>
    /// The tags the model recognises when they appear inside <see cref="SpeechRequest.Text"/> - an expressive
    /// event such as <c>&lt;laugh&gt;</c>, written in place with ordinary spaces around it. Empty when it has
    /// none; a tag not in this list is read as ordinary text.
    /// </summary>
    public IReadOnlyList<string> InlineTags { get; }

    private static string[] Copy(IReadOnlyList<string> values)
    {
        if (values == null) return Array.Empty<string>();

        string[] copy = new string[values.Count];
        for (int i = 0; i < copy.Length; i++) copy[i] = values[i];
        return copy;
    }
}
