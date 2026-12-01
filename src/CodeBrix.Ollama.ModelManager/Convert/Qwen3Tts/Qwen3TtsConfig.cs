using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;

namespace CodeBrix.Ollama.ModelManager; //was previously: conversion/qwen3tts.py@b12891, conversion/base.py@b12891;

/// <summary>
/// What a Qwen3-TTS checkpoint's two configuration files say: <c>config.json</c> - the talker (the backbone),
/// its code predictor and, for the Base variant, its speaker encoder - and <c>speech_tokenizer/config.json</c>,
/// the codec whose decoder turns the generated codes into audio.
/// </summary>
/// <remarks>
/// <para>
/// THE BACKBONE'S HYPERPARAMETERS are the engine converter's: the root of <c>config.json</c> with every key of
/// <c>talker_config</c> laid over it, and <c>vocab_size</c> replaced by <c>talker_config.text_vocab_size</c>, the
/// size of the TEXT vocabulary - <c>talker_config.vocab_size</c> is the codec's. The order of the keys is kept,
/// because the names of the codec tokens are given in the order <c>talker_config</c> lists its <c>*_id</c> keys
/// and a later key overrides an earlier one for the same row.
/// </para>
/// <para>
/// A checkpoint HAS A SPEAKER ENCODER when <c>config.json</c> carries a <c>speaker_encoder_config</c> - the Base
/// variant. The VoiceDesign and CustomVoice variants carry none, and their projector is written without one.
/// </para>
/// </remarks>
internal sealed class Qwen3TtsConfig
{
    /// <summary>The <c>architectures[0]</c> a Qwen3-TTS checkpoint declares.</summary>
    internal const string ModelArchitecture = "Qwen3TTSForConditionalGeneration";

    /// <summary>The folder inside the checkpoint that holds the speech tokenizer (the codec).</summary>
    internal const string SpeechTokenizerDirectory = "speech_tokenizer";

    private const string TalkerSection = "talker_config";
    private const string CodePredictorSection = "code_predictor_config";
    private const string SpeakerEncoderSection = "speaker_encoder_config";

    private Qwen3TtsConfig()
    {
    }

    /// <summary>The variant the checkpoint says it is (<c>tts_model_type</c>), or <see langword="null"/>.</summary>
    internal string ModelType { get; private set; }

    /// <summary>Whether the checkpoint has a speaker encoder, which only the Base variant has.</summary>
    internal bool HasSpeakerEncoder { get; private set; }

    /// <summary>
    /// The backbone's hyperparameters: the root of <c>config.json</c> with <c>talker_config</c> laid over it and
    /// the text vocabulary size in place of the codec's, in the order the keys were read.
    /// </summary>
    internal OrderedDictionary<string, JsonElement> TextParameters { get; private set; }

    /// <summary>The size of the text vocabulary (<c>talker_config.text_vocab_size</c>).</summary>
    internal long TextVocabularySize { get; private set; }

    /// <summary>The size of the codec vocabulary (<c>talker_config.vocab_size</c>).</summary>
    internal long CodecVocabularySize { get; private set; }

    /// <summary>The codec identifier that ends generation (<c>talker_config.codec_eos_token_id</c>).</summary>
    internal long CodecEndOfSpeechId { get; private set; }

    /// <summary>The name of every codec row, in codec-identifier order.</summary>
    internal IReadOnlyList<string> CodecTokenNames { get; private set; }

    /// <summary>The activation of the text projection (<c>hidden_act</c> of the backbone's hyperparameters).</summary>
    internal string HiddenActivation { get; private set; }

    /// <summary>The talker's hidden size, which is also the projector's projection dimension.</summary>
    internal long TalkerHiddenSize { get; private set; }

    /// <summary>The talker's layer count.</summary>
    internal int TalkerBlockCount { get; private set; }

    /// <summary>The code predictor's hidden size.</summary>
    internal long CodePredictorHiddenSize { get; private set; }

    /// <summary>The code predictor's feed-forward size.</summary>
    internal long CodePredictorFeedForwardSize { get; private set; }

    /// <summary>The code predictor's layer count.</summary>
    internal long CodePredictorBlockCount { get; private set; }

    /// <summary>The code predictor's attention head count.</summary>
    internal long CodePredictorHeadCount { get; private set; }

    /// <summary>The code predictor's key-value head count.</summary>
    internal long CodePredictorHeadCountKv { get; private set; }

    /// <summary>The code predictor's normalization epsilon.</summary>
    internal double CodePredictorNormEpsilon { get; private set; }

    /// <summary>The codec decoder's transformer layer count (<c>decoder_config.num_hidden_layers</c>).</summary>
    internal int DecoderLayerCount { get; private set; }

    /// <summary>How many upsampling blocks the codec decoder has (<c>decoder_config.upsampling_ratios</c>).</summary>
    internal int DecoderUpsampleBlockCount { get; private set; }

    /// <summary>How many DAC blocks the codec decoder has (<c>decoder_config.upsample_rates</c>).</summary>
    internal int DecoderDacBlockCount { get; private set; }

    /// <summary>
    /// How many stages the codec's encoder has (<c>encoder_config.upsampling_ratios</c>), or 0 when the speech
    /// tokenizer's configuration describes no encoder.
    /// </summary>
    internal int EncoderStageCount { get; private set; }

    /// <summary>The codec encoder's transformer layer count, or 0 when it describes no encoder.</summary>
    internal int EncoderLayerCount { get; private set; }

    /// <summary>Reads both configuration files of a checkpoint directory.</summary>
    /// <param name="directory">The checkpoint directory.</param>
    /// <param name="cancellationToken">A token that cancels the read.</param>
    /// <returns>The configuration.</returns>
    /// <exception cref="CheckpointFormatException">A file is missing, is not JSON, or lacks a value it needs.</exception>
    internal static async Task<Qwen3TtsConfig> LoadAsync(string directory, CancellationToken cancellationToken)
    {
        string configPath = Path.Combine(directory, "config.json");
        string codecPath = Path.Combine(directory, SpeechTokenizerDirectory, "config.json");
        if (!File.Exists(configPath))
        {
            throw new CheckpointFormatException("The folder \"" + directory + "\" holds no config.json.");
        }

        if (!File.Exists(codecPath))
        {
            throw new CheckpointFormatException("The Qwen3-TTS checkpoint in \"" + directory + "\" holds no " +
                SpeechTokenizerDirectory + "/config.json, so its speech tokenizer - the codec that turns the " +
                "generated codes into audio - cannot be converted.");
        }

        byte[] config = await File.ReadAllBytesAsync(configPath, cancellationToken).ConfigureAwait(false);
        byte[] codec = await File.ReadAllBytesAsync(codecPath, cancellationToken).ConfigureAwait(false);
        return Parse(config, configPath, codec, codecPath);
    }

    /// <summary>Parses both configuration files.</summary>
    /// <param name="config">The bytes of <c>config.json</c>.</param>
    /// <param name="configPath">Where they came from, for messages.</param>
    /// <param name="codec">The bytes of <c>speech_tokenizer/config.json</c>.</param>
    /// <param name="codecPath">Where they came from, for messages.</param>
    /// <returns>The configuration.</returns>
    internal static Qwen3TtsConfig Parse(byte[] config, string configPath, byte[] codec, string codecPath)
    {
        var result = new Qwen3TtsConfig();
        using (JsonDocument document = ParseObject(config, configPath))
        {
            result.ReadModelConfig(document.RootElement, configPath);
        }

        using (JsonDocument document = ParseObject(codec, codecPath))
        {
            result.ReadCodecConfig(document.RootElement, codecPath);
        }

        return result;
    }

    /// <summary>
    /// The first of several keys the backbone's hyperparameters hold, the way the engine's converter looks one up:
    /// the first key that is PRESENT decides, even when its value is null.
    /// </summary>
    /// <param name="keys">The keys, in the order they are tried.</param>
    /// <param name="value">The value of the first present key.</param>
    /// <returns><see langword="true"/> when one of the keys is present and its value is not null.</returns>
    internal bool TryFindTextParameter(IReadOnlyList<string> keys, out JsonElement value)
    {
        for (int i = 0; i < keys.Count; i++)
        {
            if (TextParameters.TryGetValue(keys[i], out value))
            {
                return value.ValueKind != JsonValueKind.Null;
            }
        }

        value = default;
        return false;
    }

    /// <summary>Reads a JSON number that has to be a whole number.</summary>
    /// <param name="value">The value.</param>
    /// <param name="name">What it is, for the message.</param>
    /// <param name="path">The file it came from, for the message.</param>
    /// <returns>The number.</returns>
    internal static long RequireInteger(JsonElement value, string name, string path)
    {
        if (value.ValueKind == JsonValueKind.Number && IsIntegerLiteral(value)
            && value.TryGetInt64(out long number))
        {
            return number;
        }

        throw new CheckpointFormatException("The file \"" + path + "\" gives " + name + " as " +
            value.GetRawText() + ", which is not a whole number.");
    }

    /// <summary>Reads a JSON number of any kind.</summary>
    /// <param name="value">The value.</param>
    /// <param name="name">What it is, for the message.</param>
    /// <param name="path">The file it came from, for the message.</param>
    /// <returns>The number.</returns>
    internal static double RequireNumber(JsonElement value, string name, string path)
    {
        if (value.ValueKind == JsonValueKind.Number)
        {
            return value.GetDouble();
        }

        throw new CheckpointFormatException("The file \"" + path + "\" gives " + name + " as " +
            value.GetRawText() + ", which is not a number.");
    }

    private void ReadModelConfig(JsonElement root, string path)
    {
        ModelType = root.TryGetProperty("tts_model_type", out JsonElement type)
            && type.ValueKind == JsonValueKind.String
                ? type.GetString()
                : null;
        HasSpeakerEncoder = root.TryGetProperty(SpeakerEncoderSection, out _);

        JsonElement talker = RequireObject(root, TalkerSection, path);
        CodecVocabularySize = RequireInteger(RequireProperty(talker, "vocab_size", path),
            TalkerSection + ".vocab_size", path);
        TextVocabularySize = RequireInteger(RequireProperty(talker, "text_vocab_size", path),
            TalkerSection + ".text_vocab_size", path);
        CodecEndOfSpeechId = RequireInteger(RequireProperty(talker, "codec_eos_token_id", path),
            TalkerSection + ".codec_eos_token_id", path);
        if (CodecVocabularySize <= 0 || CodecVocabularySize > int.MaxValue)
        {
            throw new CheckpointFormatException("The file \"" + path + "\" gives a codec vocabulary of " +
                CodecVocabularySize.ToString(CultureInfo.InvariantCulture) + " entries.");
        }

        if (CodecEndOfSpeechId < 0 || CodecEndOfSpeechId >= CodecVocabularySize)
        {
            throw new CheckpointFormatException("The file \"" + path + "\" gives codec_eos_token_id " +
                CodecEndOfSpeechId.ToString(CultureInfo.InvariantCulture) + ", which is outside the codec " +
                "vocabulary of " + CodecVocabularySize.ToString(CultureInfo.InvariantCulture) + " entries.");
        }

        CodecTokenNames = BuildCodecTokenNames(talker, (int)CodecVocabularySize, path);

        // The hyperparameters the backbone's keys are written from: the root, with the talker laid over it.
        var parameters = new OrderedDictionary<string, JsonElement>(StringComparer.Ordinal);
        foreach (JsonProperty property in root.EnumerateObject())
        {
            parameters[property.Name] = property.Value.Clone();
        }

        foreach (JsonProperty property in talker.EnumerateObject())
        {
            parameters[property.Name] = string.Equals(property.Name, "vocab_size", StringComparison.Ordinal)
                ? RequireProperty(talker, "text_vocab_size", path).Clone()
                : property.Value.Clone();
        }

        TextParameters = parameters;
        HiddenActivation = parameters.TryGetValue("hidden_act", out JsonElement activation)
            && activation.ValueKind == JsonValueKind.String
                ? activation.GetString()
                : null;
        TalkerHiddenSize = RequireInteger(RequireProperty(talker, "hidden_size", path),
            TalkerSection + ".hidden_size", path);
        long blocks = RequireInteger(RequireProperty(talker, "num_hidden_layers", path),
            TalkerSection + ".num_hidden_layers", path);
        if (blocks <= 0 || blocks > 4096)
        {
            throw new CheckpointFormatException("The file \"" + path + "\" gives the talker " +
                blocks.ToString(CultureInfo.InvariantCulture) + " layers.");
        }

        TalkerBlockCount = (int)blocks;

        JsonElement predictor = RequireObject(talker, CodePredictorSection, path);
        string prefix = TalkerSection + "." + CodePredictorSection + ".";
        CodePredictorHiddenSize = RequireInteger(RequireProperty(predictor, "hidden_size", path),
            prefix + "hidden_size", path);
        CodePredictorFeedForwardSize = RequireInteger(RequireProperty(predictor, "intermediate_size", path),
            prefix + "intermediate_size", path);
        CodePredictorBlockCount = RequireInteger(RequireProperty(predictor, "num_hidden_layers", path),
            prefix + "num_hidden_layers", path);
        CodePredictorHeadCount = RequireInteger(RequireProperty(predictor, "num_attention_heads", path),
            prefix + "num_attention_heads", path);
        CodePredictorHeadCountKv = RequireInteger(RequireProperty(predictor, "num_key_value_heads", path),
            prefix + "num_key_value_heads", path);
        CodePredictorNormEpsilon = RequireNumber(RequireProperty(predictor, "rms_norm_eps", path),
            prefix + "rms_norm_eps", path);
    }

    private void ReadCodecConfig(JsonElement root, string path)
    {
        JsonElement decoder = RequireObject(root, "decoder_config", path);
        DecoderLayerCount = (int)RequireInteger(RequireProperty(decoder, "num_hidden_layers", path),
            "decoder_config.num_hidden_layers", path);
        DecoderUpsampleBlockCount = RequireArrayLength(decoder, "upsampling_ratios", "decoder_config", path);
        DecoderDacBlockCount = RequireArrayLength(decoder, "upsample_rates", "decoder_config", path);

        if (root.TryGetProperty("encoder_config", out JsonElement encoder) && encoder.ValueKind == JsonValueKind.Object)
        {
            EncoderStageCount = RequireArrayLength(encoder, "upsampling_ratios", "encoder_config", path);
            EncoderLayerCount = (int)RequireInteger(RequireProperty(encoder, "num_hidden_layers", path),
                "encoder_config.num_hidden_layers", path);
        }
    }

    /// <summary>
    /// Names every codec row: <c>&lt;|codec_N|&gt;</c> to begin with, then - for every key of
    /// <c>talker_config</c> that ends in <c>_id</c>, in the order the file lists them - the row a whole number
    /// names becomes <c>&lt;|key-without-_id|&gt;</c>, and each row an object names becomes
    /// <c>&lt;|key-without-_id_subkey|&gt;</c>.
    /// </summary>
    private static List<string> BuildCodecTokenNames(JsonElement talker, int size, string path)
    {
        var names = new List<string>(size);
        for (int i = 0; i < size; i++)
        {
            names.Add("<|codec_" + i.ToString(CultureInfo.InvariantCulture) + "|>");
        }

        foreach (JsonProperty property in talker.EnumerateObject())
        {
            if (!property.Name.EndsWith("_id", StringComparison.Ordinal))
            {
                continue;
            }

            string prefix = property.Name.Substring(0, property.Name.Length - "_id".Length);
            JsonElement value = property.Value;
            if (value.ValueKind == JsonValueKind.Number && IsIntegerLiteral(value))
            {
                names[RequireRow(value, property.Name, size, path)] = "<|" + prefix + "|>";
            }
            else if (value.ValueKind == JsonValueKind.Object)
            {
                foreach (JsonProperty entry in value.EnumerateObject())
                {
                    string name = property.Name + "." + entry.Name;
                    names[RequireRow(entry.Value, name, size, path)] = "<|" + prefix + "_" + entry.Name + "|>";
                }
            }
        }

        return names;
    }

    private static int RequireRow(JsonElement value, string name, int size, string path)
    {
        long row = RequireInteger(value, TalkerSection + "." + name, path);
        if (row < 0 || row >= size)
        {
            throw new CheckpointFormatException("The file \"" + path + "\" gives " + TalkerSection + "." + name +
                " as " + row.ToString(CultureInfo.InvariantCulture) + ", which is outside the codec vocabulary " +
                "of " + size.ToString(CultureInfo.InvariantCulture) + " entries.");
        }

        return (int)row;
    }

    private static bool IsIntegerLiteral(JsonElement value)
    {
        string text = value.GetRawText();
        return text.IndexOf('.') < 0 && text.IndexOf('e') < 0 && text.IndexOf('E') < 0;
    }

    private static int RequireArrayLength(JsonElement section, string key, string sectionName, string path)
    {
        if (section.TryGetProperty(key, out JsonElement value) && value.ValueKind == JsonValueKind.Array)
        {
            return value.GetArrayLength();
        }

        throw new CheckpointFormatException("The file \"" + path + "\" has no " + sectionName + "." + key +
            " list.");
    }

    private static JsonElement RequireObject(JsonElement parent, string key, string path)
    {
        if (parent.TryGetProperty(key, out JsonElement value) && value.ValueKind == JsonValueKind.Object)
        {
            return value;
        }

        throw new CheckpointFormatException("The file \"" + path + "\" has no " + key + " object.");
    }

    private static JsonElement RequireProperty(JsonElement parent, string key, string path)
    {
        if (parent.TryGetProperty(key, out JsonElement value) && value.ValueKind != JsonValueKind.Null)
        {
            return value;
        }

        throw new CheckpointFormatException("The file \"" + path + "\" has no value for " + key + ".");
    }

    private static JsonDocument ParseObject(byte[] content, string path)
    {
        JsonDocument document;
        try
        {
            document = JsonDocument.Parse(content);
        }
        catch (JsonException exception)
        {
            throw new CheckpointFormatException("The file \"" + path + "\" is not valid JSON.", exception);
        }

        if (document.RootElement.ValueKind != JsonValueKind.Object)
        {
            document.Dispose();
            throw new CheckpointFormatException("The file \"" + path + "\" is not a JSON object.");
        }

        return document;
    }
}
