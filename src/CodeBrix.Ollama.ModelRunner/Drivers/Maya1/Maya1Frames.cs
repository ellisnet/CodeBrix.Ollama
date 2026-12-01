using System;
using System.Collections.Generic;

namespace CodeBrix.Ollama.ModelRunner; //was previously: maya-research/maya1 README.md@b1b9b38 extract_snac_codes (L461-473) and unpack_snac_from_7 (L476-503);

/// <summary>
/// Turns what Maya1 generated into the three levels of SNAC codes, exactly as the model card's reference code
/// does: cut at end-of-speech, keep the audio codes, drop an incomplete last frame, and spread each frame of
/// seven over the three levels.
/// </summary>
/// <remarks>
/// <para>
/// THE STEPS. (1) Everything from the first end-of-speech token (128258) on is discarded. (2) Only audio codes,
/// 128266 to 156937, are kept; every other id is dropped SILENTLY and frames are counted on what remains, as
/// in the reference - one stray id therefore shifts every later frame, which the reference does not detect
/// either. (3) The count is cut down to a whole number of frames of seven. (4) Frame <c>i</c>'s slots
/// <c>s0..s6</c> go to <c>L0[i] = s0</c>, <c>L1[2i] = s1</c>, <c>L1[2i+1] = s4</c>, <c>L2[4i] = s2</c>,
/// <c>L2[4i+1] = s3</c>, <c>L2[4i+2] = s5</c> and <c>L2[4i+3] = s6</c>.
/// </para>
/// <para>
/// THE VALUE OF A CODE is <c>(id - 128266) % 4096</c> for every slot, which is what the reference computes. In
/// training each slot had a band of its own - slot <c>k</c> is <c>128266 + k * 4096</c> to <c>+ 4095</c> -
/// and the two agree whenever an id is in its slot's band; an id in another slot's band is folded rather than
/// rejected, again as in the reference. <see cref="BandMismatches"/> counts them, as a diagnostic only.
/// </para>
/// </remarks>
internal sealed class Maya1Frames
{
    private Maya1Frames(long[] level0, long[] level1, long[] level2, int audioTokens, int discardedTokens, int bandMismatches)
    {
        Level0 = level0;
        Level1 = level1;
        Level2 = level2;
        AudioTokens = audioTokens;
        DiscardedTokens = discardedTokens;
        BandMismatches = bandMismatches;
    }

    /// <summary>The coarsest level, one code per frame.</summary>
    internal long[] Level0 { get; }

    /// <summary>The middle level, two codes per frame.</summary>
    internal long[] Level1 { get; }

    /// <summary>The finest level, four codes per frame.</summary>
    internal long[] Level2 { get; }

    /// <summary>The number of whole frames.</summary>
    internal int FrameCount => Level0.Length;

    /// <summary>The number of tokens that became codes: seven per frame.</summary>
    internal int AudioTokens { get; }

    /// <summary>
    /// The number of tokens before the first end-of-speech token that did not become codes: ids that are not
    /// audio codes, and the audio codes of an incomplete last frame.
    /// </summary>
    internal int DiscardedTokens { get; }

    /// <summary>How many codes sat in another slot's band and were folded into range by the modulus.</summary>
    internal int BandMismatches { get; }

    /// <summary>The three levels, coarsest first, ready for the SNAC decoder.</summary>
    internal IReadOnlyList<long[]> Levels => new[] { Level0, Level1, Level2 };

    /// <summary>Unpacks a generation.</summary>
    /// <param name="generated">The generated ids, in order. An end-of-speech token, if any, ends them.</param>
    /// <returns>The frames, which may be none.</returns>
    internal static Maya1Frames Unpack(IReadOnlyList<int> generated)
    {
        if (generated == null) throw new ArgumentNullException(nameof(generated));

        List<int> codes = new List<int>(generated.Count);
        int considered = 0;

        foreach (int token in generated)
        {
            if (token == Maya1Vocabulary.EndOfSpeech) break;

            considered++;
            if (Maya1Vocabulary.IsAudioCode(token)) codes.Add(token);
        }

        int frames = codes.Count / Maya1Vocabulary.TokensPerFrame;
        long[] level0 = new long[frames];
        long[] level1 = new long[2 * frames];
        long[] level2 = new long[4 * frames];
        int mismatches = 0;

        for (int i = 0; i < frames; i++)
        {
            int start = i * Maya1Vocabulary.TokensPerFrame;
            long[] slot = new long[Maya1Vocabulary.TokensPerFrame];

            for (int k = 0; k < slot.Length; k++)
            {
                int offset = codes[start + k] - Maya1Vocabulary.FirstAudioCode;
                slot[k] = offset % Maya1Vocabulary.CodebookSize;
                if (offset / Maya1Vocabulary.CodebookSize != k) mismatches++;
            }

            level0[i] = slot[0];
            level1[2 * i] = slot[1];
            level1[2 * i + 1] = slot[4];
            level2[4 * i] = slot[2];
            level2[4 * i + 1] = slot[3];
            level2[4 * i + 2] = slot[5];
            level2[4 * i + 3] = slot[6];
        }

        int audio = frames * Maya1Vocabulary.TokensPerFrame;
        return new Maya1Frames(level0, level1, level2, audio, considered - audio, mismatches);
    }
}
