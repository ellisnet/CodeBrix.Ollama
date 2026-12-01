using System;

namespace CodeBrix.Ollama.ModelRunner; //was previously: huggingface/transformers generation/logits_process.py@v4.57.3 (RepetitionPenalty, MinNewTokensLength, SuppressTokens, Temperature, TopK, TopP processors) and QwenLM/Qwen3-TTS modeling_qwen3_tts.py@022e286 generate (L2044-2066);

/// <summary>
/// The talker's sampler: draws each frame's first code from the talker's 3,072 codec logits exactly as the
/// reference's <c>generate</c> does, in managed code.
/// </summary>
/// <remarks>
/// <para>
/// THE REFERENCE'S PROCESSORS, in transformers 4.57's order: the repetition penalty over every DISTINCT code
/// generated so far (<c>score &lt; 0 ? score * p : score / p</c>; the prompt is embeddings, so there are no
/// prompt ids to penalize); end-of-speech (2150) at minus infinity while fewer than <c>min_new_tokens</c> frames
/// exist; every code from 2048 to 3071 other than end-of-speech at minus infinity (the reference's
/// <c>suppress_tokens</c>, L2059-2063), which leaves the 2,048 codebook entries and end-of-speech; temperature;
/// top-k, keeping every code tied with the k-th; top-p over the ascending cumulative probabilities, keeping at
/// least the most likely code, and skipped at 1.0 as transformers skips it; then a draw from the softmax.
/// </para>
/// <para>
/// WHY NOT THE ENGINE'S SAMPLER CHAIN. The talker's logits are only its last 3,072 of a 155,008-entry row (the
/// text ids are minus infinity), and the suppression, the minimum and the penalty window all count in codec
/// ids; doing it here over the 3,072 is exact, cheap and readable, and is what upstream's llama-tts does NOT do
/// (it applies min-p 0.05, no minimum and no suppression).
/// </para>
/// <para>
/// THE DRAW uses <see cref="SpeechNoise"/>'s uniform stream from the synthesis's seed: the softmax is formed in
/// double precision and the first code whose cumulative probability exceeds the uniform number is taken. A
/// temperature of 0 takes the most likely code (the first, on a tie) and draws nothing. It is not PyTorch's
/// generator, so a seed reproduces a run of this library, never a run of the reference.
/// </para>
/// </remarks>
internal sealed class Qwen3TtsSampler
{
    private readonly Qwen3TtsSettings settings;
    private readonly SpeechNoise random;
    private readonly bool[] seen = new bool[Qwen3TtsVocabulary.CodecVocabularySize];
    private readonly float[] scores = new float[Qwen3TtsVocabulary.CodecVocabularySize];
    private readonly int[] order = new int[Qwen3TtsVocabulary.CodecVocabularySize];
    private int generated;

    /// <summary>Creates the sampler for one synthesis.</summary>
    /// <param name="settings">The talker's settings.</param>
    /// <param name="seed">The synthesis's seed.</param>
    internal Qwen3TtsSampler(Qwen3TtsSettings settings, uint seed)
    {
        this.settings = settings ?? throw new ArgumentNullException(nameof(settings));
        random = new SpeechNoise(seed);
    }

    /// <summary>How many frames have been sampled so far, not counting end-of-speech.</summary>
    internal int Generated => generated;

    /// <summary>Samples the next frame's first code and records it.</summary>
    /// <param name="codecLogits">The talker's 3,072 codec logits for this frame.</param>
    /// <returns>A codebook entry (0 to 2047) or end-of-speech (2150).</returns>
    internal int Next(ReadOnlySpan<float> codecLogits)
    {
        if (codecLogits.Length != Qwen3TtsVocabulary.CodecVocabularySize)
        {
            throw new ArgumentException($"The talker writes {Qwen3TtsVocabulary.CodecVocabularySize} codec logits, not {codecLogits.Length}.", nameof(codecLogits));
        }

        codecLogits.CopyTo(scores);
        Process(scores, seen, generated, settings, order);

        int code = settings.Temperature <= 0f ? ArgMax(scores) : Draw(scores, random.NextUniform());
        if (code != Qwen3TtsVocabulary.CodecEosCode)
        {
            seen[code] = true;
            generated++;
        }

        return code;
    }

    /// <summary>
    /// Applies the reference's processors to one frame's scores, in place: penalty, minimum, suppression, and -
    /// unless the temperature is 0 - temperature, top-k and top-p.
    /// </summary>
    /// <param name="scores">The 3,072 codec logits; rewritten.</param>
    /// <param name="seen">Which codes have been generated so far.</param>
    /// <param name="generated">How many frames have been generated so far.</param>
    /// <param name="settings">The talker's settings.</param>
    /// <param name="order">Scratch space of the scores' length, for top-p's sort.</param>
    internal static void Process(Span<float> scores, ReadOnlySpan<bool> seen, int generated, Qwen3TtsSettings settings, int[] order)
    {
        float penalty = settings.RepetitionPenalty;
        if (penalty != 1f)
        {
            for (int code = 0; code < scores.Length; code++)
            {
                if (!seen[code]) continue;
                float score = scores[code];
                scores[code] = score < 0f ? score * penalty : score / penalty;
            }
        }

        if (generated < settings.MinNewTokens) scores[Qwen3TtsVocabulary.CodecEosCode] = float.NegativeInfinity;

        for (int code = Qwen3TtsVocabulary.CodebookSize; code < scores.Length; code++)
        {
            if (code != Qwen3TtsVocabulary.CodecEosCode) scores[code] = float.NegativeInfinity;
        }

        if (settings.Temperature <= 0f) return;

        if (settings.Temperature != 1f)
        {
            for (int code = 0; code < scores.Length; code++) scores[code] /= settings.Temperature;
        }

        if (settings.TopK > 0 && settings.TopK < scores.Length) KeepTopK(scores, settings.TopK);
        if (settings.TopP < 1f) KeepTopP(scores, settings.TopP, order);
    }

    /// <summary>Keeps the codes whose score is at least the k-th largest, as transformers' TopKLogitsWarper does - ties included.</summary>
    internal static void KeepTopK(Span<float> scores, int k)
    {
        float[] sorted = scores.ToArray();
        Array.Sort(sorted);
        float threshold = sorted[sorted.Length - k];

        for (int code = 0; code < scores.Length; code++)
        {
            if (scores[code] < threshold) scores[code] = float.NegativeInfinity;
        }
    }

    /// <summary>
    /// Removes the codes whose ascending cumulative probability is at most <c>1 - p</c>, always keeping the most
    /// likely one, as transformers' TopPLogitsWarper does.
    /// </summary>
    internal static void KeepTopP(Span<float> scores, float p, int[] order)
    {
        int n = scores.Length;
        float[] keys = scores.ToArray();
        for (int i = 0; i < n; i++) order[i] = i;
        Array.Sort(keys, order, 0, n);

        double max = keys[n - 1];
        if (double.IsNegativeInfinity(max)) return;

        double total = 0;
        for (int i = 0; i < n; i++) total += Math.Exp(keys[i] - max);

        double cumulative = 0;
        double limit = 1.0 - p;
        for (int i = 0; i < n - 1; i++)
        {
            cumulative += Math.Exp(keys[i] - max) / total;
            if (cumulative > limit) break;
            scores[order[i]] = float.NegativeInfinity;
        }
    }

    /// <summary>Draws from the softmax of the scores with one uniform number.</summary>
    /// <param name="scores">The processed scores.</param>
    /// <param name="uniform">A number at least 0 and below 1.</param>
    /// <returns>The code drawn.</returns>
    internal static int Draw(ReadOnlySpan<float> scores, double uniform)
    {
        double max = double.NegativeInfinity;
        for (int code = 0; code < scores.Length; code++)
        {
            if (scores[code] > max) max = scores[code];
        }

        if (double.IsNegativeInfinity(max)) throw new InvalidOperationException("Every code was removed; there is nothing to sample.");

        double total = 0;
        for (int code = 0; code < scores.Length; code++) total += Math.Exp(scores[code] - max);

        double target = uniform * total;
        double cumulative = 0;
        int last = -1;
        for (int code = 0; code < scores.Length; code++)
        {
            double weight = Math.Exp(scores[code] - max);
            if (weight <= 0) continue;

            cumulative += weight;
            last = code;
            if (cumulative > target) return code;
        }

        return last;
    }

    /// <summary>The highest-scoring code; the first on a tie.</summary>
    internal static int ArgMax(ReadOnlySpan<float> scores)
    {
        int best = 0;
        for (int code = 1; code < scores.Length; code++)
        {
            if (scores[code] > scores[best]) best = code;
        }

        return best;
    }
}
