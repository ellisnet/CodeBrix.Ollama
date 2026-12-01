namespace CodeBrix.Ollama.ModelRunner;

/// <summary>
/// One token a <see cref="SentencePieceBpeTokenizer"/> wrote: its text as the vocabulary spells it, its number,
/// and whether it is an added token matched literally in the input rather than a piece of ordinary text.
/// </summary>
/// <param name="Text">
/// The token's text as the vocabulary spells it: <c>▁Hello</c>, a byte-fallback token such as <c>&lt;0xE4&gt;</c>,
/// or an added token's content.
/// </param>
/// <param name="Id">The token's number.</param>
/// <param name="IsAdded">Whether it is an added token matched literally in the input.</param>
/// <param name="IsSpecial">Whether it is an added token the files call special.</param>
internal readonly record struct SentencePieceBpeToken(string Text, int Id, bool IsAdded, bool IsSpecial);
