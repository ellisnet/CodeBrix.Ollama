namespace CodeBrix.Ollama.ModelRunner;

/// <summary>
/// The order a token-level generation runs temperature and the truncating samplers in. Penalties always come
/// first and the draw always comes last; what differs is where temperature sits.
/// </summary>
/// <remarks>
/// The difference is not cosmetic. Top-p keeps the smallest set of tokens whose probabilities add up to p,
/// and those probabilities depend on the temperature: computed before it, the set is the unscaled
/// distribution's; computed after it, it is the scaled one's. At a temperature well below one the two sets
/// are different sizes, and a model trained and published with one order samples differently under the
/// other.
/// </remarks>
internal enum TokenSamplerOrder
{
    /// <summary>
    /// llama.cpp's own front end, and the order <see cref="IRunningModel.GenerateAsync"/> uses: top-k,
    /// typical-p, top-p and min-p on the unscaled logits, then temperature, then the draw.
    /// </summary>
    Engine = 0,

    /// <summary>
    /// Hugging Face transformers' <c>generate()</c> (<c>_get_logits_processor</c>, 4.57): temperature first,
    /// then top-k, top-p, min-p and typical-p on the scaled logits, then the draw. The order a model whose
    /// reference inference is a transformers script was published with.
    /// </summary>
    Transformers = 1,
}
