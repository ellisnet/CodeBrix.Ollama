namespace CodeBrix.Ollama.ModelRunner;

/// <summary>
/// One row of Qwen3-TTS's talker prompt, as the token ids whose embeddings it is the sum of: a text-side token
/// and, for most rows, a codec-side token. Both are GGUF ids, and both embeddings come from the same table.
/// </summary>
/// <remarks>
/// The reference keeps the two sides in two tables - <c>text_projection(text_embedding(t))</c> and
/// <c>codec_embedding(c)</c> - and the converter folds both into the GGUF's <c>token_embd</c>, the text rows
/// already projected; so <c>P(t) + C(c)</c> is the sum of rows <c>t</c> and <c>CodecBase + c</c> of that one
/// table.
/// </remarks>
internal readonly record struct Qwen3TtsRow(int Text, int Codec)
{
    /// <summary>The <see cref="Codec"/> of a row with no codec side.</summary>
    internal const int NoCodec = -1;

    /// <summary>A row with a text side only.</summary>
    /// <param name="text">The text-side token.</param>
    /// <returns>The row.</returns>
    internal static Qwen3TtsRow TextOnly(int text) => new Qwen3TtsRow(text, NoCodec);

    /// <summary>Whether the row has a codec side.</summary>
    internal bool HasCodec => Codec != NoCodec;
}
