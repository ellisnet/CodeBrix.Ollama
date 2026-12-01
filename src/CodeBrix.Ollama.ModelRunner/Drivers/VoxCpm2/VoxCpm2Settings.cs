using System;

namespace CodeBrix.Ollama.ModelRunner; //was previously: OpenBMB/VoxCPM src/voxcpm/core.py@300e426 (VoxCPM._generate's defaults) and src/voxcpm/model/voxcpm2.py@300e426 (_generate_with_prompt_cache, L937-978);

/// <summary>
/// The settings one VoxCPM2 synthesis runs under: the model's options, a request's overrides, and the limits
/// they make for a prompt of a given length.
/// </summary>
/// <remarks>
/// <para>
/// WHAT A REQUEST MAY OVERRIDE. A token here is a PATCH: one language-model step, four latent frames, 0.16 s of
/// audio. <see cref="SpeechGenerationOptions.MaxNewTokens"/> is VoxCPM's <c>max_len</c> (4096 by default), and
/// the publisher's own cap of <c>int(L * 6.0 + 10)</c> patches for a text of <c>L</c> tokens still applies on
/// top of it. <see cref="SpeechGenerationOptions.MinNewTokens"/> is the fewest patches the audio can have: the
/// stop head is obeyed at step <c>i</c> only once <c>i + 1 &gt;= MinNewTokens</c>, so the default, 4, is VoxCPM's
/// <c>min_len = 2</c> (<c>if i &gt; min_len and stop</c>). The sampling settings - temperature, top-p, top-k and
/// the repetition penalty - have no meaning for a model whose language models emit hidden states rather than
/// sampled tokens, and are refused by name.
/// </para>
/// <para>
/// THE CACHE BOUNDS IT TOO. The text-semantic LM's cache holds 8192 positions, the prompt's and one per step;
/// a limit that would need more is lowered to fit, and a synthesis that reaches the lowered limit reports
/// <see cref="FinishReason.ContextFull"/> rather than <see cref="FinishReason.Length"/>.
/// </para>
/// </remarks>
internal sealed class VoxCpm2Settings
{
    private VoxCpm2Settings(int maxNewTokens, int minNewTokens)
    {
        MaxNewTokens = maxNewTokens;
        MinNewTokens = minNewTokens;
    }

    /// <summary>The most patches allowed, before the text's own cap: <c>max_len</c>.</summary>
    internal int MaxNewTokens { get; }

    /// <summary>The fewest patches the audio can have: the stop head is obeyed at step <c>i</c> once <c>i + 1 &gt;= this</c>.</summary>
    internal int MinNewTokens { get; }

    /// <summary>The bundle's defaults with a request's overrides applied, each checked.</summary>
    /// <param name="overrides">The request's overrides, or <see langword="null"/> for none.</param>
    /// <param name="bundle">The bundle, whose <c>generation</c> block holds the publisher's defaults.</param>
    /// <returns>The settings.</returns>
    /// <exception cref="NotSupportedException">A sampling setting was given.</exception>
    /// <exception cref="ArgumentOutOfRangeException">A limit is outside its range.</exception>
    internal static VoxCpm2Settings Resolve(SpeechGenerationOptions overrides, VoxCpm2Bundle bundle)
    {
        SpeechGenerationOptions given = overrides ?? new SpeechGenerationOptions();

        Refuse(given.Temperature.HasValue, nameof(SpeechGenerationOptions.Temperature));
        Refuse(given.TopP.HasValue, nameof(SpeechGenerationOptions.TopP));
        Refuse(given.TopK.HasValue, nameof(SpeechGenerationOptions.TopK));
        Refuse(given.RepetitionPenalty.HasValue, nameof(SpeechGenerationOptions.RepetitionPenalty));

        int maximum = given.MaxNewTokens ?? bundle.MaxLen;
        if (maximum < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(SpeechGenerationOptions.MaxNewTokens), maximum,
                "At least one patch must be allowed.");
        }

        // The publisher's minimum gives way to a smaller maximum the caller asked for; a minimum the caller asked
        // for does not.
        int minimum = given.MinNewTokens ?? Math.Min(bundle.MinLen + 2, maximum);
        if (minimum < 0 || minimum > maximum)
        {
            throw new ArgumentOutOfRangeException(nameof(SpeechGenerationOptions.MinNewTokens), minimum,
                $"The minimum must be at least 0 and at most the maximum ({maximum}).");
        }

        return new VoxCpm2Settings(maximum, minimum);
    }

    /// <summary>The limits for a prompt: how many patches, and why the last one would end it.</summary>
    /// <param name="textLength"><c>L</c>, the text's tokens without the appended audio-start token.</param>
    /// <param name="promptLength"><c>N</c>, every prompt token.</param>
    /// <param name="bundle">The bundle.</param>
    /// <returns>The limits.</returns>
    /// <exception cref="ArgumentException">The prompt leaves the cache no room for a single patch.</exception>
    internal VoxCpm2Limits LimitsFor(int textLength, int promptLength, VoxCpm2Bundle bundle)
    {
        // Python's int() truncates toward nought, as a cast does.
        double byText = Math.Floor(textLength * bundle.MaxLenRatio + bundle.MaxLenOffset);
        int maximum = (int)Math.Min(byText, MaxNewTokens);
        FinishReason atLimit = FinishReason.Length;

        int room = bundle.MaxPositions - promptLength;
        if (room < 1)
        {
            throw new ArgumentException(
                $"The text is {promptLength} tokens with the audio-start token, and the VoxCPM2 cache holds "
                + $"{bundle.MaxPositions} positions for the text and every patch. Split the text at sentence "
                + "boundaries and synthesize the pieces one at a time.",
                nameof(textLength));
        }

        if (maximum > room)
        {
            maximum = room;
            atLimit = FinishReason.ContextFull;
        }

        return new VoxCpm2Limits(Math.Max(maximum, 1), MinNewTokens, atLimit, textLength * bundle.RetryBadCaseRatioThreshold);
    }

    private static void Refuse(bool given, string name)
    {
        if (!given) return;

        throw new NotSupportedException(
            $"VoxCPM2 does not sample tokens, so {nameof(SpeechGenerationOptions)}.{name} has no meaning for it: its "
            + "language models emit hidden states and each patch is drawn by a flow-matching sampler from seeded noise. "
            + $"Leave it null; {nameof(VoxCpm2Options)} holds the sampler's own settings.");
    }
}
