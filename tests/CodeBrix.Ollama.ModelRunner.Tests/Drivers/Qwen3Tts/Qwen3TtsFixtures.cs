using System.Collections.Generic;

namespace CodeBrix.Ollama.ModelRunner.Tests;

/// <summary>
/// The ids of the real Qwen3-TTS 1.7B talker vocabulary, as the inference spec gives them (section 2 and 4.3.2)
/// and as the converted VoiceDesign GGUF carries them - read from its header on 2026-12-01 - so the unit tests
/// build exactly the dictionary the driver builds from the real file.
/// </summary>
internal static class Qwen3TtsFixtures
{
    /// <summary>The GGUF vocabulary size: 151,936 text entries and 3,072 codec entries.</summary>
    internal const int VocabularySize = 155008;

    /// <summary><c>&lt;|codec_0|&gt;</c>.</summary>
    internal const int CodecBase = 151936;

    internal const int EndOfText = 151643;
    internal const int ImStart = 151644;
    internal const int ImEnd = 151645;
    internal const int TtsPad = 151671;
    internal const int TtsBos = 151672;
    internal const int TtsEos = 151673;
    internal const int CodecPad = 154084;
    internal const int CodecBos = 154085;
    internal const int CodecEos = 154086;
    internal const int Think = 154090;
    internal const int NoThink = 154091;
    internal const int ThinkBos = 154092;
    internal const int ThinkEos = 154093;
    internal const int English = 153986;
    internal const int German = 153989;
    internal const int Chinese = 153991;

    /// <summary><c>assistant</c> and <c>user</c>, ordinary text tokens.</summary>
    internal const int Assistant = 77091;
    internal const int User = 872;

    /// <summary><c>\n</c>.</summary>
    internal const int Newline = 198;

    /// <summary>The ten languages of the 1.7B checkpoints, by name, with their GGUF ids (151936 + codec id).</summary>
    internal static readonly IReadOnlyDictionary<string, int> LanguageTokens = new Dictionary<string, int>
    {
        ["english"] = 153986,
        ["german"] = 153989,
        ["spanish"] = 153990,
        ["chinese"] = 153991,
        ["japanese"] = 153994,
        ["french"] = 153997,
        ["korean"] = 154000,
        ["russian"] = 154005,
        ["italian"] = 154006,
        ["portuguese"] = 154007,
    };

    /// <summary>The control tokens of the real vocabulary, by text, as the driver's scan of it returns them.</summary>
    internal static Dictionary<string, int> Tokens()
    {
        Dictionary<string, int> tokens = new Dictionary<string, int>
        {
            ["<|endoftext|>"] = EndOfText,
            ["<|im_start|>"] = ImStart,
            ["<|im_end|>"] = ImEnd,
            ["<tts_pad>"] = TtsPad,
            ["<tts_text_bos>"] = TtsBos,
            ["<tts_text_eod>"] = TtsEos,
            ["<|codec_0|>"] = CodecBase,
            ["<|codec_1|>"] = CodecBase + 1,
            ["<|codec_pad|>"] = CodecPad,
            ["<|codec_bos|>"] = CodecBos,
            ["<|codec_eos_token|>"] = CodecEos,
            ["<|codec_think|>"] = Think,
            ["<|codec_nothink|>"] = NoThink,
            ["<|codec_think_bos|>"] = ThinkBos,
            ["<|codec_think_eos|>"] = ThinkEos,
            ["<think>"] = 151667,
        };

        foreach (KeyValuePair<string, int> language in LanguageTokens)
        {
            tokens["<|codec_language_" + language.Key + "|>"] = language.Value;
        }

        return tokens;
    }

    /// <summary>The vocabulary the driver resolves from the real file.</summary>
    internal static Qwen3TtsVocabulary Vocabulary() => Qwen3TtsVocabulary.Resolve(Tokens(), VocabularySize, "qwen3tts.gguf");

    /// <summary>The model the driver describes for the real VoiceDesign pair.</summary>
    internal static SpeechModelMetadata Metadata() => new SpeechModelMetadata(
        Qwen3TtsSpeechModel.Kind, Qwen3TtsSpeechModel.SampleRate, 1, true,
        Qwen3TtsLanguages.Tags(LanguageTokens), System.Array.Empty<string>());
}
