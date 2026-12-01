using System;
using System.Collections.Generic;

namespace SpeechModelTester.ModelRunning;

/// <summary>
/// What to say and how: the text, the voice description, the language when the model takes one, the seed
/// that makes the run repeatable, and any per-model generation overrides.
/// </summary>
public sealed class SpeechRequest
{
    /// <summary>The seed value the native engine reserves to mean "choose one at random".</summary>
    public const uint ReservedSeed = uint.MaxValue;

    private static readonly IReadOnlyDictionary<string, double> NoOverrides =
        new Dictionary<string, double>(StringComparer.Ordinal);

    /// <summary>
    /// Describes one request.
    /// </summary>
    /// <param name="text">The text to speak. It may carry the model's own inline tags, such as Maya1's <c>&lt;laugh&gt;</c>.</param>
    /// <param name="voice">The voice description.</param>
    /// <param name="language">The language, for a model that takes one, or <see langword="null"/>.</param>
    /// <param name="seed">The seed; any value but <see cref="ReservedSeed"/>.</param>
    /// <param name="generation">
    /// Per-model generation overrides by name, for example "temperature" or "top_p", or
    /// <see langword="null"/> for none. The names are the model's business: a synthesizer rejects one it
    /// does not know with <see cref="SpeechRunningFailure.InvalidSetting"/>.
    /// </param>
    /// <exception cref="ArgumentException">The text or the voice is blank, or an override value is not finite.</exception>
    /// <exception cref="ArgumentOutOfRangeException">The seed is <see cref="ReservedSeed"/>.</exception>
    public SpeechRequest(
        string text,
        string voice,
        string language,
        uint seed,
        IReadOnlyDictionary<string, double> generation)
    {
        if (string.IsNullOrWhiteSpace(text))
        {
            throw new ArgumentException("There is no text to speak.", nameof(text));
        }
        if (string.IsNullOrWhiteSpace(voice))
        {
            throw new ArgumentException("A voice description is required.", nameof(voice));
        }
        if (seed == ReservedSeed)
        {
            throw new ArgumentOutOfRangeException(
                nameof(seed), seed, "The seed 4294967295 is reserved by the native engine to mean 'random'.");
        }

        var copy = new Dictionary<string, double>(StringComparer.Ordinal);
        if (generation != null)
        {
            foreach (KeyValuePair<string, double> entry in generation)
            {
                if (double.IsNaN(entry.Value) || double.IsInfinity(entry.Value))
                {
                    throw new ArgumentException(
                        "The generation override '" + entry.Key + "' is not a finite number.", nameof(generation));
                }
                copy[entry.Key] = entry.Value;
            }
        }

        Text = text;
        Voice = voice;
        Language = string.IsNullOrWhiteSpace(language) ? null : language;
        Seed = seed;
        Generation = copy.Count == 0 ? NoOverrides : copy;
    }

    /// <summary>Gets the text to speak.</summary>
    public string Text { get; }

    /// <summary>Gets the voice description.</summary>
    public string Voice { get; }

    /// <summary>Gets the language, or <see langword="null"/> when none was given.</summary>
    public string Language { get; }

    /// <summary>Gets the seed.</summary>
    public uint Seed { get; }

    /// <summary>Gets the per-model generation overrides by name. Empty, never <see langword="null"/>.</summary>
    public IReadOnlyDictionary<string, double> Generation { get; }
}
