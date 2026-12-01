using System.Collections.Generic;

namespace CodeBrix.Ollama.ModelRunner; //was previously: maya-research/maya1 README.md@b1b9b38 and tokenizer_config.json@9ba3f6f (token ids only);

/// <summary>
/// The token ids Maya1's prompt and output are built out of, and the expressive tags its tokenizer knows. All of
/// them are the publisher's, from <c>tokenizer_config.json</c>'s <c>added_tokens_decoder</c> and the model
/// card's reference code.
/// </summary>
/// <remarks>
/// <para>
/// THE FRAMING. A prompt is <c>[SOH, BOS] + tokens('&lt;description="D"&gt; T') + [EOT, EOH, SOA, SOS]</c>:
/// start of the human turn, the text's own beginning-of-sequence token, the description and the text, the
/// text's end-of-turn token, end of the human turn, start of the AI turn, start of speech. The model then
/// writes audio codes until it writes end-of-speech.
/// </para>
/// <para>
/// THE AUDIO CODES are the 7 * 4096 ids from <see cref="FirstAudioCode"/> to <see cref="LastAudioCode"/>. Seven
/// of them make one SNAC frame of 2048 samples at 24 kHz.
/// </para>
/// </remarks>
internal static class Maya1Vocabulary
{
    /// <summary>The vocabulary's size: 128000 byte-pair tokens and 28960 added ones.</summary>
    internal const int Size = 156960;

    /// <summary>The first id that is not an ordinary byte-pair token: <c>&lt;|begin_of_text|&gt;</c>.</summary>
    internal const int FirstSpecial = 128000;

    /// <summary><c>&lt;|begin_of_text|&gt;</c>, the text's beginning-of-sequence token, which goes SECOND, after <see cref="StartOfHuman"/>.</summary>
    internal const int BeginningOfText = 128000;

    /// <summary><c>&lt;|eot_id|&gt;</c>, which ends the text inside the human turn. The GGUF's end-of-sequence token, and NOT a stop.</summary>
    internal const int EndOfText = 128009;

    /// <summary><c>&lt;custom_token_1&gt;</c>, start of speech: the last token of every prompt.</summary>
    internal const int StartOfSpeech = 128257;

    /// <summary><c>&lt;custom_token_2&gt;</c>, end of speech: the ONLY token that ends a generation.</summary>
    internal const int EndOfSpeech = 128258;

    /// <summary><c>&lt;custom_token_3&gt;</c>, start of the human turn: the first token of every prompt.</summary>
    internal const int StartOfHuman = 128259;

    /// <summary><c>&lt;custom_token_4&gt;</c>, end of the human turn.</summary>
    internal const int EndOfHuman = 128260;

    /// <summary><c>&lt;custom_token_5&gt;</c>, start of the AI turn.</summary>
    internal const int StartOfAi = 128261;

    /// <summary><c>&lt;custom_token_10&gt;</c>, the first audio code.</summary>
    internal const int FirstAudioCode = 128266;

    /// <summary><c>&lt;custom_token_28681&gt;</c>, the last audio code: <c>128266 + 7 * 4096 - 1</c>.</summary>
    internal const int LastAudioCode = 156937;

    /// <summary>The entries in each SNAC codebook, and the width of each frame slot's band of ids.</summary>
    internal const int CodebookSize = 4096;

    /// <summary>The audio codes in one SNAC frame.</summary>
    internal const int TokensPerFrame = 7;

    /// <summary>The samples of 24 kHz audio one frame decodes to: 85.3 ms.</summary>
    internal const int SamplesPerFrame = 2048;

    /// <summary>The first expressive tag, <c>&lt;angry&gt;</c>.</summary>
    internal const int FirstTag = 156940;

    /// <summary>The last expressive tag, <c>&lt;whisper&gt;</c>.</summary>
    internal const int LastTag = 156959;

    /// <summary>
    /// The twenty expressive tags, in id order from <see cref="FirstTag"/>. Each is one CONTROL token, which the
    /// tokenizer recognises only with special-token parsing on. The publisher's <c>emotions.txt</c> lists
    /// seventeen of them; the tokenizer has all twenty.
    /// </summary>
    internal static readonly IReadOnlyList<string> Tags = new[]
    {
        "<angry>", "<appalled>", "<chuckle>", "<cry>", "<curious>",
        "<disappointed>", "<excited>", "<exhale>", "<gasp>", "<giggle>",
        "<gulp>", "<laugh>", "<laugh_harder>", "<mischievous>", "<sarcastic>",
        "<scream>", "<sigh>", "<sing>", "<snort>", "<whisper>",
    };

    /// <summary>Whether an id is an audio code.</summary>
    /// <param name="token">The id.</param>
    /// <returns>Whether it is from <see cref="FirstAudioCode"/> to <see cref="LastAudioCode"/>.</returns>
    internal static bool IsAudioCode(int token) => token >= FirstAudioCode && token <= LastAudioCode;

    /// <summary>Whether an id is one of the expressive tags.</summary>
    /// <param name="token">The id.</param>
    /// <returns>Whether it is from <see cref="FirstTag"/> to <see cref="LastTag"/>.</returns>
    internal static bool IsTag(int token) => token >= FirstTag && token <= LastTag;
}
