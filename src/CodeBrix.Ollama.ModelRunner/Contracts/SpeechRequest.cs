using System;

namespace CodeBrix.Ollama.ModelRunner;

/// <summary>
/// One piece of speech to synthesize: the text, how it should sound, and the seed that makes it repeatable.
/// </summary>
/// <remarks>
/// The same request type is taken by every <see cref="ISpeechModel"/>. A model that has no use for one of
/// the members says so through its <see cref="ISpeechModel.Metadata"/>: a voice description is used only when
/// <see cref="SpeechModelMetadata.AcceptsVoiceDescription"/> is set, and a language must be one of
/// <see cref="SpeechModelMetadata.Languages"/>.
/// </remarks>
public sealed class SpeechRequest
{
    private uint? _seed;

    /// <summary>Creates an empty request; set <see cref="Text"/> before using it.</summary>
    public SpeechRequest()
    {
    }

    /// <summary>Creates a request for a piece of text.</summary>
    /// <param name="text">The text to speak.</param>
    public SpeechRequest(string text)
    {
        Text = text;
    }

    /// <summary>
    /// The text to speak. Required. It is spoken as written - nothing is trimmed, normalized or expanded - and
    /// it may carry the inline tags the model lists in <see cref="SpeechModelMetadata.InlineTags"/>. Keep it
    /// to what the model can say in one call; see <see cref="ISpeechModel"/> on long text.
    /// </summary>
    public string Text { get; set; }

    /// <summary>
    /// A free-text description of the voice: age, gender, accent, pitch, timbre, pacing, emotion, the setting
    /// it is spoken in. <see langword="null"/> (the default) uses the model's own default voice. Ignored by a
    /// model whose <see cref="SpeechModelMetadata.AcceptsVoiceDescription"/> is false.
    /// </summary>
    public string VoiceDescription { get; set; }

    /// <summary>
    /// The language the text is written in, as a BCP-47 tag such as <c>en</c> or <c>en-GB</c>.
    /// <see langword="null"/> (the default) leaves it to the model. A language the model does not list in
    /// <see cref="SpeechModelMetadata.Languages"/> is refused rather than ignored.
    /// </summary>
    public string Language { get; set; }

    /// <summary>
    /// The seed every random choice of this synthesis is drawn from. <see langword="null"/> (the default)
    /// draws a fresh one; either way <see cref="SpeechResult.Seed"/> reports the seed that was used, and
    /// passing it back reproduces the audio on the same model file, settings, build and hardware.
    /// </summary>
    /// <remarks>
    /// 0 through 4294967294 are accepted. 0xFFFFFFFF (the native engine's "random" sentinel, and what an
    /// unchecked conversion of -1 produces) is refused; use <see langword="null"/> to ask for randomness.
    /// </remarks>
    /// <exception cref="ArgumentOutOfRangeException">The value is 0xFFFFFFFF.</exception>
    public uint? Seed
    {
        get => _seed;
        set
        {
            if (value == uint.MaxValue)
                throw new ArgumentOutOfRangeException(nameof(Seed), value,
                    "Seed 0xFFFFFFFF (an unchecked conversion of -1 to uint) is reserved. Use null for a fresh random seed.");
            _seed = value;
        }
    }

    /// <summary>
    /// Overrides of the model's own generation settings, or <see langword="null"/> (the default) for the
    /// settings the model was published with. A setting the model cannot honour is refused by name.
    /// </summary>
    public SpeechGenerationOptions Options { get; set; }
}
