namespace CodeBrix.Ollama.ModelRunner;

/// <summary>
/// Overrides of a speech model's own generation settings, for one <see cref="SpeechRequest"/>. Every property
/// is <see langword="null"/> by default, which means "the value the model was published with" - and those
/// values are the right ones unless there is a measured reason to change them.
/// </summary>
/// <remarks>
/// <para>
/// THE SAME NAMES MEAN THE SAME THING ON EVERY MODEL, and a model that has no such setting refuses it by name
/// with <see cref="System.NotSupportedException"/> rather than ignoring it. A value outside its range is
/// refused with <see cref="System.ArgumentOutOfRangeException"/>. Each model documents its own defaults.
/// </para>
/// <para>
/// TOKENS ARE THE MODEL'S OWN UNIT. For a model whose language model writes audio codes, a token is one code,
/// and how many make a second of audio is a fact about that model: for Maya1, about 82 tokens.
/// </para>
/// </remarks>
public sealed class SpeechGenerationOptions
{
    /// <summary>
    /// Sampling temperature. Lower is steadier and higher is more varied; 0 always takes the most likely token,
    /// which for a speech model usually makes worse audio, not better. Finite and at least 0.
    /// </summary>
    public float? Temperature { get; set; }

    /// <summary>Keep the smallest set of tokens whose probabilities add up to this. Above 0 and at most 1; 1 keeps every token.</summary>
    public float? TopP { get; set; }

    /// <summary>Keep only this many of the most likely tokens. At least 0; 0 keeps every token.</summary>
    public int? TopK { get; set; }

    /// <summary>The penalty on tokens already seen. Finite and above 0; 1 applies none.</summary>
    public float? RepetitionPenalty { get; set; }

    /// <summary>
    /// The most tokens the model may generate, which is the longest piece of audio one call can produce. At
    /// least 1. A call that reaches it ends with <see cref="FinishReason.Length"/>: the audio is cut off and
    /// the text should be split.
    /// </summary>
    public int? MaxNewTokens { get; set; }

    /// <summary>
    /// How many tokens the model must generate before it may end the audio. At least 0 and at most the
    /// effective <see cref="MaxNewTokens"/>.
    /// </summary>
    public int? MinNewTokens { get; set; }
}
