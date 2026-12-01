using System;
using System.Collections.Generic;

namespace CodeBrix.Ollama.ModelRunner; //was previously: Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign config.json@5ecdb67 (talker_config codec ids) and ggml-org/llama.cpp conversion/qwen3tts.py@b12887 (vocabulary layout);

/// <summary>
/// The ids of Qwen3-TTS's talker vocabulary that the prompt and the sampler are built from - found by their
/// text in the loaded GGUF and held to the checkpoint's own numbers.
/// </summary>
/// <remarks>
/// <para>
/// THE LAYOUT. The GGUF vocabulary is the Qwen2 text vocabulary (151,936 entries, the added tokens at 151,643
/// and up) followed by the talker's 3,072 codec entries, so codec id <c>c</c> is GGUF token
/// <c>CodecBase + c</c> and the talker's 3,072 logits sit at the end of every logit row (the converter
/// prepends minus infinity for the text ids). The converter names every codec entry <c>&lt;|codec_{c}|&gt;</c>
/// and then renames the ones <c>talker_config</c> names: <c>&lt;|codec_pad|&gt;</c> is 2148,
/// <c>&lt;|codec_bos|&gt;</c> 2149, <c>&lt;|codec_eos_token|&gt;</c> 2150, <c>&lt;|codec_think|&gt;</c> 2154,
/// <c>&lt;|codec_nothink|&gt;</c> 2155, <c>&lt;|codec_think_bos|&gt;</c> 2156, <c>&lt;|codec_think_eos|&gt;</c>
/// 2157, and every language <c>&lt;|codec_language_{name}|&gt;</c> (English 2050 ... Portuguese 2071).
/// </para>
/// <para>
/// THE CHECK. Each control token is looked up by its text, as upstream's helper does, and its id is then held
/// to <c>CodecBase</c> plus the checkpoint's codec id: a vocabulary laid out any other way would make the
/// talker read the wrong rows, and is refused at load rather than producing noise.
/// </para>
/// </remarks>
internal sealed class Qwen3TtsVocabulary
{
    /// <summary>The talker's codec vocabulary: the size of its output head (<c>talker_config.vocab_size</c>).</summary>
    internal const int CodecVocabularySize = 3072;

    /// <summary>The codes a frame's first code may be: 0 to 2047 (the codebook), besides end-of-speech.</summary>
    internal const int CodebookSize = 2048;

    /// <summary>The codes one frame has: the talker's and the code predictor's fifteen (<c>num_code_groups</c>).</summary>
    internal const int CodesPerFrame = 16;

    /// <summary>The codec pad id (<c>codec_pad_id</c>).</summary>
    internal const int CodecPadCode = 2148;

    /// <summary>The codec begin id (<c>codec_bos_id</c>).</summary>
    internal const int CodecBosCode = 2149;

    /// <summary>End-of-speech (<c>codec_eos_token_id</c>).</summary>
    internal const int CodecEosCode = 2150;

    /// <summary>The "think" preamble code (<c>codec_think_id</c>), used when a language is given.</summary>
    internal const int ThinkCode = 2154;

    /// <summary>The "no think" preamble code (<c>codec_nothink_id</c>), used when the language is left to the model.</summary>
    internal const int NoThinkCode = 2155;

    /// <summary>The preamble's opening code (<c>codec_think_bos_id</c>).</summary>
    internal const int ThinkBosCode = 2156;

    /// <summary>The preamble's closing code (<c>codec_think_eos_id</c>).</summary>
    internal const int ThinkEosCode = 2157;

    /// <summary>The prefix of a language's codec token.</summary>
    internal const string LanguageTokenPrefix = "<|codec_language_";

    private Qwen3TtsVocabulary()
    {
    }

    /// <summary>The GGUF id of codec 0; codec <c>c</c> is <c>CodecBase + c</c>.</summary>
    internal int CodecBase { get; private init; }

    /// <summary>The first added token (<c>&lt;|endoftext|&gt;</c>, 151643): text and descriptions may hold no token at or above it.</summary>
    internal int FirstSpecial { get; private init; }

    /// <summary><c>&lt;|im_start|&gt;</c> (151644).</summary>
    internal int ImStart { get; private init; }

    /// <summary><c>&lt;|im_end|&gt;</c> (151645).</summary>
    internal int ImEnd { get; private init; }

    /// <summary><c>&lt;tts_pad&gt;</c> (151671): the text side of every row that carries no text.</summary>
    internal int TtsPad { get; private init; }

    /// <summary><c>&lt;tts_text_bos&gt;</c> (151672): the text side of the row before the text.</summary>
    internal int TtsBos { get; private init; }

    /// <summary><c>&lt;tts_text_eod&gt;</c> (151673): the text side of the row after the text.</summary>
    internal int TtsEos { get; private init; }

    /// <summary>The language codec tokens, by the name in their text (<c>english</c>, <c>german</c>, ...), to GGUF ids.</summary>
    internal IReadOnlyDictionary<string, int> Languages { get; private init; }

    /// <summary>Whether the vocabulary names speakers (<c>&lt;|spk_id_...|&gt;</c>), which only a CustomVoice checkpoint does.</summary>
    internal bool HasSpeakers { get; private init; }

    /// <summary>The GGUF id of a codec id.</summary>
    /// <param name="code">The codec id, 0 to 3071.</param>
    /// <returns>The GGUF token id.</returns>
    internal int Codec(int code) => CodecBase + code;

    /// <summary>
    /// Finds the ids in a vocabulary given as (text, id) pairs - every token from the first added one on - and
    /// holds them to the checkpoint's layout.
    /// </summary>
    /// <param name="tokens">The vocabulary's tokens by text. Only added and codec tokens need be present.</param>
    /// <param name="vocabularySize">The vocabulary's size.</param>
    /// <param name="path">The file, for the message.</param>
    /// <returns>The ids.</returns>
    /// <exception cref="ModelLoadException">A token is missing, or is not where the checkpoint puts it.</exception>
    internal static Qwen3TtsVocabulary Resolve(IReadOnlyDictionary<string, int> tokens, int vocabularySize, string path)
    {
        if (tokens == null) throw new ArgumentNullException(nameof(tokens));

        List<string> problems = new List<string>();

        int Find(string text)
        {
            if (tokens.TryGetValue(text, out int id)) return id;
            problems.Add($"it has no '{text}' token");
            return -1;
        }

        int codecBase = Find("<|codec_0|>");
        (string Text, int Code)[] codecs =
        {
            ("<|codec_pad|>", CodecPadCode),
            ("<|codec_bos|>", CodecBosCode),
            ("<|codec_eos_token|>", CodecEosCode),
            ("<|codec_think|>", ThinkCode),
            ("<|codec_nothink|>", NoThinkCode),
            ("<|codec_think_bos|>", ThinkBosCode),
            ("<|codec_think_eos|>", ThinkEosCode),
        };

        foreach ((string text, int code) in codecs)
        {
            int id = Find(text);
            if (id >= 0 && codecBase >= 0 && id != codecBase + code)
            {
                problems.Add($"'{text}' is token {id}, not codec {code} (token {codecBase + code})");
            }
        }

        if (codecBase >= 0 && vocabularySize != codecBase + CodecVocabularySize)
        {
            problems.Add(
                $"it has {vocabularySize} tokens where the {CodecVocabularySize} codec tokens from {codecBase} on end at "
                + $"{codecBase + CodecVocabularySize}");
        }

        int firstSpecial = Find("<|endoftext|>");
        int imStart = Find("<|im_start|>");
        int imEnd = Find("<|im_end|>");
        int ttsPad = Find("<tts_pad>");
        int ttsBos = Find("<tts_text_bos>");
        int ttsEos = Find("<tts_text_eod>");

        Dictionary<string, int> languages = new Dictionary<string, int>(StringComparer.Ordinal);
        bool speakers = false;
        foreach (KeyValuePair<string, int> entry in tokens)
        {
            if (entry.Key.StartsWith("<|spk_id_", StringComparison.Ordinal)) speakers = true;
            if (!entry.Key.StartsWith(LanguageTokenPrefix, StringComparison.Ordinal) || !entry.Key.EndsWith("|>", StringComparison.Ordinal)) continue;

            string name = entry.Key.Substring(LanguageTokenPrefix.Length, entry.Key.Length - LanguageTokenPrefix.Length - 2);
            if (codecBase >= 0 && (entry.Value < codecBase || entry.Value >= codecBase + CodecVocabularySize))
            {
                problems.Add($"its language token '{entry.Key}' is token {entry.Value}, outside the codec range");
                continue;
            }

            languages[name] = entry.Value;
        }

        if (languages.Count == 0) problems.Add($"it has no '{LanguageTokenPrefix}...|>' tokens");

        if (problems.Count > 0)
        {
            throw new ModelLoadException(
                $"'{path}' is not a Qwen3-TTS talker: " + string.Join("; ", problems) + ".");
        }

        return new Qwen3TtsVocabulary
        {
            CodecBase = codecBase,
            FirstSpecial = firstSpecial,
            ImStart = imStart,
            ImEnd = imEnd,
            TtsPad = ttsPad,
            TtsBos = ttsBos,
            TtsEos = ttsEos,
            Languages = languages,
            HasSpeakers = speakers,
        };
    }
}
