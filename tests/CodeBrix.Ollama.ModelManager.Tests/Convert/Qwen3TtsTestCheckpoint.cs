using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Text;
using System.Text.Json;

namespace CodeBrix.Ollama.ModelManager.Tests;

/// <summary>
/// A tiny Qwen3-TTS checkpoint written into a folder of the test's own: every file the publisher ships, shaped
/// exactly like the real ones - the same configuration keys, the same tensor names, the same data types (the
/// model in bfloat16, the speech tokenizer in single precision) - but with a hidden size of four, one talker
/// layer, one code-predictor layer, a codec vocabulary just past the 1,024 rows the suppression covers, and a
/// speech tokenizer with one transformer layer and two DAC blocks.
/// </summary>
/// <remarks>
/// <para>
/// Most values are multiples of 1/8 between -1 and 1, which every type the converter writes holds exactly, so
/// a copied tensor can be compared bit for bit. The tensors whose transforms the tests work out by hand carry
/// values chosen for that: an identity first projection layer and a doubling second one with a bias of one, so
/// that a text row <c>e</c> folds to <c>2 * silu(e) + 1</c>; codebook sums and usage counts that divide evenly,
/// and one usage count of zero; snake parameters of zero; and code-predictor tables filled with their index.
/// </para>
/// <para>
/// The Base variant adds <c>speaker_encoder_config</c> and an ECAPA speaker encoder; the VoiceDesign variant has
/// neither, exactly as the published checkpoints differ.
/// </para>
/// </remarks>
internal sealed class Qwen3TtsTestCheckpoint : IDisposable
{
    internal const int TextVocabulary = 16;
    internal const int VocabularyJsonTokens = 12;
    internal const int CodecVocabulary = 1040;
    internal const int Hidden = 4;
    internal const int FeedForward = 8;
    internal const int Heads = 2;
    internal const int KvHeads = 1;
    internal const int HeadDim = 2;
    internal const int PredictorHidden = 4;
    internal const int PredictorFeedForward = 8;
    internal const int PredictorVocabulary = 8;
    internal const int CodebookSize = 4;
    internal const int CodebookDim = 2;
    internal const int Latent = 4;
    internal const int DecoderHidden = 4;
    internal const int DecoderDim = 8;
    internal const int CodecEndOfSpeech = 1032;

    private static readonly UTF8Encoding Utf8NoPreamble = new UTF8Encoding(false);

    internal Qwen3TtsTestCheckpoint(bool withSpeakerEncoder)
    {
        DirectoryPath = Path.Combine(AppContext.BaseDirectory, "Convert", "scratch",
            "qwen3tts-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(Path.Combine(DirectoryPath, "speech_tokenizer"));
        WithSpeakerEncoder = withSpeakerEncoder;
        WriteText("config.json", BuildConfig(withSpeakerEncoder));
        WriteText("generation_config.json",
            "{\"do_sample\": true, \"repetition_penalty\": 1.05, \"temperature\": 0.9, \"top_p\": 1.0, " +
            "\"top_k\": 50, \"subtalker_dosample\": true, \"max_new_tokens\": 8192}");
        WriteText("tokenizer_config.json", BuildTokenizerConfig());
        WriteText("vocab.json", BuildVocabulary());
        WriteText("merges.txt", "Ġ Ġ\na b\nab c\n");
        WriteText("preprocessor_config.json", "{\"padding_side\": \"left\", \"processor_class\": \"Qwen3TTSProcessor\"}");
        WriteText("README.md", "---\nlicense: apache-2.0\npipeline_tag: text-to-speech\n---\n\n# Qwen3-TTS\n");
        WriteText("speech_tokenizer/config.json", BuildCodecConfig());
        WriteSafetensors(Path.Combine(DirectoryPath, "model.safetensors"), BuildModelTensors(withSpeakerEncoder), true);
        WriteSafetensors(Path.Combine(DirectoryPath, "speech_tokenizer", "model.safetensors"), BuildCodecTensors(), false);
    }

    internal string DirectoryPath { get; }

    internal bool WithSpeakerEncoder { get; }

    internal void WriteText(string name, string content)
    {
        File.WriteAllText(Path.Combine(DirectoryPath, name), content, Utf8NoPreamble);
    }

    internal void RewriteText(string name, string oldText, string newText)
    {
        string path = Path.Combine(DirectoryPath, name);
        string content = File.ReadAllText(path, Encoding.UTF8);
        if (!content.Contains(oldText, StringComparison.Ordinal))
        {
            throw new InvalidOperationException("The file " + name + " does not hold \"" + oldText + "\".");
        }

        File.WriteAllText(path, content.Replace(oldText, newText, StringComparison.Ordinal), Utf8NoPreamble);
    }

    /// <summary>The generic value of element <paramref name="index"/> of a tensor: a multiple of 1/8 in [-1, 1].</summary>
    internal static float Value(string name, long index)
    {
        int seed = 0;
        foreach (char character in name)
        {
            seed = (seed * 31 + character) & 0x7fff;
        }

        return ((seed + index) % 17 - 8) / 8f;
    }

    public void Dispose()
    {
        try
        {
            if (Directory.Exists(DirectoryPath))
            {
                Directory.Delete(DirectoryPath, true);
            }
        }
        catch (IOException)
        {
        }
        catch (UnauthorizedAccessException)
        {
        }
    }

    private static string BuildConfig(bool withSpeakerEncoder)
    {
        string speaker = withSpeakerEncoder
            ? "  \"tts_model_type\": \"base\",\n  \"speaker_encoder_config\": {\"enc_dim\": 4, \"sample_rate\": 24000},\n"
            : "  \"tts_model_type\": \"voice_design\",\n";
        return "{\n" +
            "  \"architectures\": [\"Qwen3TTSForConditionalGeneration\"],\n" +
            "  \"assistant_token_id\": 5,\n" +
            "  \"im_end_token_id\": 13,\n" +
            "  \"im_start_token_id\": 12,\n" +
            "  \"model_type\": \"qwen3_tts\",\n" +
            "  \"tokenizer_type\": \"qwen3_tts_tokenizer_12hz\",\n" +
            "  \"tts_model_size\": \"tiny\",\n" +
            speaker +
            "  \"talker_config\": {\n" +
            "    \"attention_bias\": false,\n" +
            "    \"code_predictor_config\": {\n" +
            "      \"head_dim\": 2, \"hidden_act\": \"silu\", \"hidden_size\": 4, \"intermediate_size\": 8,\n" +
            "      \"max_position_embeddings\": 64, \"num_attention_heads\": 2, \"num_code_groups\": 16,\n" +
            "      \"num_hidden_layers\": 1, \"num_key_value_heads\": 1, \"rms_norm_eps\": 1e-06,\n" +
            "      \"rope_scaling\": null, \"rope_theta\": 1000000, \"vocab_size\": 8\n" +
            "    },\n" +
            "    \"codec_bos_id\": 1031,\n" +
            "    \"codec_eos_token_id\": 1032,\n" +
            "    \"codec_think_id\": 1033,\n" +
            "    \"codec_language_id\": {\"chinese\": 1025, \"english\": 1024},\n" +
            "    \"codec_nothink_id\": 1034,\n" +
            "    \"codec_pad_id\": 1030,\n" +
            "    \"codec_think_bos_id\": 1035,\n" +
            "    \"codec_think_eos_id\": 1036,\n" +
            "    \"spk_id\": {},\n" +
            "    \"spk_is_dialect\": {},\n" +
            "    \"head_dim\": 2,\n" +
            "    \"hidden_act\": \"silu\",\n" +
            "    \"hidden_size\": 4,\n" +
            "    \"intermediate_size\": 8,\n" +
            "    \"max_position_embeddings\": 64,\n" +
            "    \"model_type\": \"qwen3_tts_talker\",\n" +
            "    \"num_attention_heads\": 2,\n" +
            "    \"num_code_groups\": 16,\n" +
            "    \"num_hidden_layers\": 1,\n" +
            "    \"num_key_value_heads\": 1,\n" +
            "    \"rms_norm_eps\": 1e-06,\n" +
            "    \"rope_scaling\": {\"interleaved\": true, \"mrope_section\": [1, 0, 0], \"rope_type\": \"default\", \"type\": \"default\"},\n" +
            "    \"rope_theta\": 1000000,\n" +
            "    \"sliding_window\": null,\n" +
            "    \"text_hidden_size\": 4,\n" +
            "    \"text_vocab_size\": 16,\n" +
            "    \"use_sliding_window\": false,\n" +
            "    \"vocab_size\": 1040\n" +
            "  },\n" +
            "  \"transformers_version\": \"4.57.3\"\n" +
            "}\n";
    }

    private static string BuildTokenizerConfig()
    {
        return "{\n" +
            "  \"add_bos_token\": false,\n" +
            "  \"add_prefix_space\": false,\n" +
            "  \"added_tokens_decoder\": {\n" +
            "    \"12\": {\"content\": \"<|im_start|>\", \"lstrip\": false, \"normalized\": false, \"rstrip\": false, \"single_word\": false, \"special\": true},\n" +
            "    \"13\": {\"content\": \"<tool_call>\", \"lstrip\": false, \"normalized\": false, \"rstrip\": false, \"single_word\": false, \"special\": false},\n" +
            "    \"14\": {\"content\": \"<|fim_prefix|>\", \"lstrip\": false, \"normalized\": false, \"rstrip\": false, \"single_word\": false, \"special\": false}\n" +
            "  },\n" +
            "  \"bos_token\": null,\n" +
            "  \"clean_up_tokenization_spaces\": false,\n" +
            "  \"eos_token\": \"<|im_start|>\",\n" +
            "  \"errors\": \"replace\",\n" +
            "  \"model_max_length\": 131072,\n" +
            "  \"pad_token\": \"<|im_start|>\",\n" +
            "  \"split_special_tokens\": false,\n" +
            "  \"tokenizer_class\": \"Qwen2Tokenizer\",\n" +
            "  \"unk_token\": null\n" +
            "}\n";
    }

    private static string BuildVocabulary()
    {
        string[] tokens = { "a", "b", "c", "ab", "abc", "Ġ", "ĠĠ", "d", "e", "f", "g", "h" };
        var json = new StringBuilder("{");
        for (int i = 0; i < tokens.Length; i++)
        {
            if (i > 0)
            {
                json.Append(", ");
            }

            json.Append(JsonSerializer.Serialize(tokens[i])).Append(": ").Append(i.ToString(CultureInfo.InvariantCulture));
        }

        return json.Append('}').ToString();
    }

    private static string BuildCodecConfig()
    {
        return "{\n" +
            "  \"architectures\": [\"Qwen3TTSTokenizerV2Model\"],\n" +
            "  \"model_type\": \"qwen3_tts_tokenizer_12hz\",\n" +
            "  \"output_sample_rate\": 24000,\n" +
            "  \"decode_upsample_rate\": 1920,\n" +
            "  \"encoder_config\": {\"num_hidden_layers\": 1, \"upsampling_ratios\": [2]},\n" +
            "  \"decoder_config\": {\n" +
            "    \"codebook_dim\": 4, \"codebook_size\": 4, \"latent_dim\": 4, \"decoder_dim\": 8, \"hidden_size\": 4,\n" +
            "    \"intermediate_size\": 8, \"num_hidden_layers\": 1, \"num_attention_heads\": 2, \"num_key_value_heads\": 2,\n" +
            "    \"num_quantizers\": 16, \"rms_norm_eps\": 1e-05, \"rope_theta\": 10000, \"sliding_window\": 72,\n" +
            "    \"upsample_rates\": [2, 2], \"upsampling_ratios\": [2]\n" +
            "  }\n" +
            "}\n";
    }

    private static List<TestTensor> BuildModelTensors(bool withSpeakerEncoder)
    {
        var tensors = new List<TestTensor>();
        tensors.Add(TestTensor.Generic("talker.codec_head.weight", CodecVocabulary, Hidden));
        tensors.Add(TestTensor.Generic("talker.model.codec_embedding.weight", CodecVocabulary, Hidden));

        // Text rows 0, 1 and 2 are 0, 1 and -1 everywhere, which the tests fold by hand; the rest are generic.
        var embedding = new float[TextVocabulary * Hidden];
        for (int row = 0; row < TextVocabulary; row++)
        {
            for (int column = 0; column < Hidden; column++)
            {
                embedding[row * Hidden + column] = row switch
                {
                    0 => 0f,
                    1 => 1f,
                    2 => -1f,
                    _ => Value("talker.model.text_embedding.weight", row * Hidden + column),
                };
            }
        }

        tensors.Add(new TestTensor("talker.model.text_embedding.weight", new long[] { TextVocabulary, Hidden }, embedding));
        tensors.Add(new TestTensor("talker.text_projection.linear_fc1.weight", new long[] { Hidden, Hidden }, Identity(Hidden, 1f)));
        tensors.Add(new TestTensor("talker.text_projection.linear_fc1.bias", new long[] { Hidden }, Filled(Hidden, 0f)));
        tensors.Add(new TestTensor("talker.text_projection.linear_fc2.weight", new long[] { Hidden, Hidden }, Identity(Hidden, 2f)));
        tensors.Add(new TestTensor("talker.text_projection.linear_fc2.bias", new long[] { Hidden }, Filled(Hidden, 1f)));

        const string layer = "talker.model.layers.0.";
        tensors.Add(TestTensor.Generic(layer + "input_layernorm.weight", Hidden));
        tensors.Add(TestTensor.Generic(layer + "self_attn.q_proj.weight", Heads * HeadDim, Hidden));
        tensors.Add(TestTensor.Generic(layer + "self_attn.k_proj.weight", KvHeads * HeadDim, Hidden));
        tensors.Add(TestTensor.Generic(layer + "self_attn.v_proj.weight", KvHeads * HeadDim, Hidden));
        tensors.Add(TestTensor.Generic(layer + "self_attn.o_proj.weight", Hidden, Heads * HeadDim));
        tensors.Add(TestTensor.Generic(layer + "self_attn.q_norm.weight", HeadDim));
        tensors.Add(TestTensor.Generic(layer + "self_attn.k_norm.weight", HeadDim));
        tensors.Add(TestTensor.Generic(layer + "post_attention_layernorm.weight", Hidden));
        tensors.Add(TestTensor.Generic(layer + "mlp.gate_proj.weight", FeedForward, Hidden));
        tensors.Add(TestTensor.Generic(layer + "mlp.up_proj.weight", FeedForward, Hidden));
        tensors.Add(TestTensor.Generic(layer + "mlp.down_proj.weight", Hidden, FeedForward));
        tensors.Add(TestTensor.Generic("talker.model.norm.weight", Hidden));

        const string predictor = "talker.code_predictor.";
        tensors.Add(TestTensor.Generic(predictor + "small_to_mtp_projection.weight", PredictorHidden, Hidden));
        tensors.Add(TestTensor.Generic(predictor + "small_to_mtp_projection.bias", PredictorHidden));
        for (int i = 0; i < 15; i++)
        {
            string index = i.ToString(CultureInfo.InvariantCulture);
            tensors.Add(new TestTensor(predictor + "model.codec_embedding." + index + ".weight",
                new long[] { PredictorVocabulary, Hidden }, Filled(PredictorVocabulary * Hidden, i / 8f)));
            tensors.Add(new TestTensor(predictor + "lm_head." + index + ".weight",
                new long[] { PredictorVocabulary, PredictorHidden }, Filled(PredictorVocabulary * PredictorHidden, -i / 8f)));
        }

        const string predictorLayer = predictor + "model.layers.0.";
        tensors.Add(TestTensor.Generic(predictorLayer + "input_layernorm.weight", PredictorHidden));
        tensors.Add(TestTensor.Generic(predictorLayer + "self_attn.q_proj.weight", Heads * HeadDim, PredictorHidden));
        tensors.Add(TestTensor.Generic(predictorLayer + "self_attn.k_proj.weight", KvHeads * HeadDim, PredictorHidden));
        tensors.Add(TestTensor.Generic(predictorLayer + "self_attn.v_proj.weight", KvHeads * HeadDim, PredictorHidden));
        tensors.Add(TestTensor.Generic(predictorLayer + "self_attn.o_proj.weight", PredictorHidden, Heads * HeadDim));
        tensors.Add(TestTensor.Generic(predictorLayer + "self_attn.q_norm.weight", HeadDim));
        tensors.Add(TestTensor.Generic(predictorLayer + "self_attn.k_norm.weight", HeadDim));
        tensors.Add(TestTensor.Generic(predictorLayer + "post_attention_layernorm.weight", PredictorHidden));
        tensors.Add(TestTensor.Generic(predictorLayer + "mlp.gate_proj.weight", PredictorFeedForward, PredictorHidden));
        tensors.Add(TestTensor.Generic(predictorLayer + "mlp.up_proj.weight", PredictorFeedForward, PredictorHidden));
        tensors.Add(TestTensor.Generic(predictorLayer + "mlp.down_proj.weight", PredictorHidden, PredictorFeedForward));
        tensors.Add(TestTensor.Generic(predictor + "model.norm.weight", PredictorHidden));

        if (withSpeakerEncoder)
        {
            const string s = "speaker_encoder.";
            AddConv(tensors, s + "blocks.0.conv", 4, 2, 5);
            for (int block = 1; block <= 3; block++)
            {
                string b = s + "blocks." + block.ToString(CultureInfo.InvariantCulture) + ".";
                AddConv(tensors, b + "tdnn1.conv", 4, 4, 1);
                AddConv(tensors, b + "tdnn2.conv", 4, 4, 1);
                AddConv(tensors, b + "se_block.conv1", 2, 4, 1);
                AddConv(tensors, b + "se_block.conv2", 4, 2, 1);
                for (int unit = 0; unit < 2; unit++)
                {
                    AddConv(tensors, b + "res2net_block.blocks." + unit.ToString(CultureInfo.InvariantCulture) + ".conv", 2, 2, 3);
                }
            }

            AddConv(tensors, s + "mfa.conv", 12, 12, 1);
            AddConv(tensors, s + "asp.conv", 12, 2, 1);
            AddConv(tensors, s + "asp.tdnn.conv", 2, 36, 1);
            AddConv(tensors, s + "fc", Hidden, 24, 1);
        }

        return tensors;
    }

    private static List<TestTensor> BuildCodecTensors()
    {
        var tensors = new List<TestTensor>();
        const string q = "decoder.quantizer.";
        foreach (string part in new[] { "rvq_first", "rvq_rest" })
        {
            tensors.Add(TestTensor.Generic(q + part + ".input_proj.weight", CodebookDim, Latent, 1));
            tensors.Add(TestTensor.Generic(q + part + ".output_proj.weight", Latent, CodebookDim, 1));
            int layers = part == "rvq_first" ? 1 : 15;
            for (int i = 0; i < layers; i++)
            {
                string layer = q + part + ".vq.layers." + i.ToString(CultureInfo.InvariantCulture) + "._codebook.";
                // Rows [2, 4], [1, 3], [0.5, 0.25], [3, 6] over usage 2, 0.5, 0 and 3, plus the layer index in row 3.
                tensors.Add(new TestTensor(layer + "embedding_sum", new long[] { CodebookSize, CodebookDim },
                    new[] { 2f, 4f, 1f, 3f, 0.5f, 0.25f, 3f + i, 6f }));
                tensors.Add(new TestTensor(layer + "cluster_usage", new long[] { CodebookSize }, new[] { 2f, 0.5f, 0f, 3f }));
            }
        }

        tensors.Add(TestTensor.Generic("decoder.pre_conv.conv.weight", DecoderDim, Latent, 3));
        tensors.Add(TestTensor.Generic("decoder.pre_conv.conv.bias", DecoderDim));
        const string t = "decoder.pre_transformer.";
        tensors.Add(TestTensor.Generic(t + "input_proj.weight", DecoderHidden, DecoderDim));
        tensors.Add(TestTensor.Generic(t + "input_proj.bias", DecoderHidden));
        tensors.Add(TestTensor.Generic(t + "output_proj.weight", DecoderDim, DecoderHidden));
        tensors.Add(TestTensor.Generic(t + "output_proj.bias", DecoderDim));
        tensors.Add(TestTensor.Generic(t + "norm.weight", DecoderHidden));
        string l = t + "layers.0.";
        tensors.Add(TestTensor.Generic(l + "input_layernorm.weight", DecoderHidden));
        tensors.Add(TestTensor.Generic(l + "self_attn.q_proj.weight", DecoderDim, DecoderHidden));
        tensors.Add(TestTensor.Generic(l + "self_attn.k_proj.weight", DecoderDim, DecoderHidden));
        tensors.Add(TestTensor.Generic(l + "self_attn.v_proj.weight", DecoderDim, DecoderHidden));
        tensors.Add(TestTensor.Generic(l + "self_attn.o_proj.weight", DecoderHidden, DecoderDim));
        tensors.Add(TestTensor.Generic(l + "self_attn_layer_scale.scale", DecoderHidden));
        tensors.Add(TestTensor.Generic(l + "post_attention_layernorm.weight", DecoderHidden));
        tensors.Add(TestTensor.Generic(l + "mlp.gate_proj.weight", DecoderDim, DecoderHidden));
        tensors.Add(TestTensor.Generic(l + "mlp.up_proj.weight", DecoderDim, DecoderHidden));
        tensors.Add(TestTensor.Generic(l + "mlp.down_proj.weight", DecoderHidden, DecoderDim));
        tensors.Add(TestTensor.Generic(l + "mlp_layer_scale.scale", DecoderHidden));

        const string u = "decoder.upsample.0.";
        tensors.Add(TestTensor.Generic(u + "0.conv.weight", DecoderDim, DecoderDim, 2));
        tensors.Add(TestTensor.Generic(u + "0.conv.bias", DecoderDim));
        tensors.Add(TestTensor.Generic(u + "1.dwconv.conv.weight", DecoderDim, 1, 7));
        tensors.Add(TestTensor.Generic(u + "1.dwconv.conv.bias", DecoderDim));
        tensors.Add(TestTensor.Generic(u + "1.norm.weight", DecoderDim));
        tensors.Add(TestTensor.Generic(u + "1.norm.bias", DecoderDim));
        tensors.Add(TestTensor.Generic(u + "1.pwconv1.weight", 16, DecoderDim));
        tensors.Add(TestTensor.Generic(u + "1.pwconv1.bias", 16));
        tensors.Add(TestTensor.Generic(u + "1.pwconv2.weight", DecoderDim, 16));
        tensors.Add(TestTensor.Generic(u + "1.pwconv2.bias", DecoderDim));
        tensors.Add(TestTensor.Generic(u + "1.gamma", DecoderDim));

        tensors.Add(TestTensor.Generic("decoder.decoder.0.conv.weight", 8, DecoderDim, 7));
        tensors.Add(TestTensor.Generic("decoder.decoder.0.conv.bias", 8));
        int[] inputs = { 8, 4 };
        int[] outputs = { 4, 2 };
        for (int block = 0; block < 2; block++)
        {
            string d = "decoder.decoder." + (block + 1).ToString(CultureInfo.InvariantCulture) + ".block.";
            AddSnake(tensors, d + "0", inputs[block]);
            tensors.Add(TestTensor.Generic(d + "1.conv.weight", inputs[block], outputs[block], 4));
            tensors.Add(TestTensor.Generic(d + "1.conv.bias", outputs[block]));
            for (int unit = 0; unit < 3; unit++)
            {
                string r = d + (unit + 2).ToString(CultureInfo.InvariantCulture) + ".";
                AddSnake(tensors, r + "act1", outputs[block]);
                tensors.Add(TestTensor.Generic(r + "conv1.conv.weight", outputs[block], outputs[block], 7));
                tensors.Add(TestTensor.Generic(r + "conv1.conv.bias", outputs[block]));
                AddSnake(tensors, r + "act2", outputs[block]);
                tensors.Add(TestTensor.Generic(r + "conv2.conv.weight", outputs[block], outputs[block], 1));
                tensors.Add(TestTensor.Generic(r + "conv2.conv.bias", outputs[block]));
            }
        }

        AddSnake(tensors, "decoder.decoder.3", 2);
        tensors.Add(TestTensor.Generic("decoder.decoder.4.conv.weight", 1, 2, 7));
        tensors.Add(TestTensor.Generic("decoder.decoder.4.conv.bias", 1));

        // The speech tokenizer's encoder, which every variant ships and only Base's projector carries.
        const string e = "encoder.encoder.layers.";
        tensors.Add(TestTensor.Generic(e + "0.conv.weight", 2, 1, 7));
        tensors.Add(TestTensor.Generic(e + "0.conv.bias", 2));
        tensors.Add(TestTensor.Generic(e + "1.block.1.conv.weight", 1, 2, 3));
        tensors.Add(TestTensor.Generic(e + "1.block.1.conv.bias", 1));
        tensors.Add(TestTensor.Generic(e + "1.block.3.conv.weight", 2, 1, 1));
        tensors.Add(TestTensor.Generic(e + "1.block.3.conv.bias", 2));
        tensors.Add(TestTensor.Generic(e + "3.conv.weight", 4, 2, 4));
        tensors.Add(TestTensor.Generic(e + "3.conv.bias", 4));
        tensors.Add(TestTensor.Generic(e + "5.conv.weight", 4, 4, 3));
        tensors.Add(TestTensor.Generic(e + "5.conv.bias", 4));
        tensors.Add(TestTensor.Generic("encoder.downsample.conv.weight", 4, 4, 4));
        const string et = "encoder.encoder_transformer.layers.0.";
        tensors.Add(TestTensor.Generic(et + "input_layernorm.weight", 4));
        tensors.Add(TestTensor.Generic(et + "input_layernorm.bias", 4));
        tensors.Add(TestTensor.Generic(et + "self_attn.q_proj.weight", 4, 4));
        tensors.Add(TestTensor.Generic(et + "self_attn.k_proj.weight", 4, 4));
        tensors.Add(TestTensor.Generic(et + "self_attn.v_proj.weight", 4, 4));
        tensors.Add(TestTensor.Generic(et + "self_attn.o_proj.weight", 4, 4));
        tensors.Add(TestTensor.Generic(et + "self_attn_layer_scale.scale", 4));
        tensors.Add(TestTensor.Generic(et + "post_attention_layernorm.weight", 4));
        tensors.Add(TestTensor.Generic(et + "post_attention_layernorm.bias", 4));
        tensors.Add(TestTensor.Generic(et + "mlp.fc1.weight", 8, 4));
        tensors.Add(TestTensor.Generic(et + "mlp.fc2.weight", 4, 8));
        tensors.Add(TestTensor.Generic(et + "mlp_layer_scale.scale", 4));
        foreach (string part in new[] { "semantic", "acoustic" })
        {
            string p = "encoder.quantizer." + part + "_residual_vector_quantizer.";
            tensors.Add(TestTensor.Generic(p + "input_proj.weight", CodebookDim, 4, 1));
            tensors.Add(TestTensor.Generic(p + "output_proj.weight", 4, CodebookDim, 1));
            int layers = part == "semantic" ? 1 : 15;
            for (int i = 0; i < layers; i++)
            {
                string layer = p + "layers." + i.ToString(CultureInfo.InvariantCulture) + ".codebook.";
                tensors.Add(new TestTensor(layer + "embed_sum", new long[] { CodebookSize, CodebookDim },
                    new[] { 2f, 4f, 1f, 3f, 0.5f, 0.25f, 3f, 6f }));
                tensors.Add(new TestTensor(layer + "cluster_usage", new long[] { CodebookSize }, new[] { 2f, 0.5f, 0f, 3f }));
                tensors.Add(new TestTensor(layer + "initialized", new long[] { 1 }, new[] { 1f }));
            }
        }

        return tensors;
    }

    private static void AddConv(List<TestTensor> tensors, string name, long outChannels, long inChannels, long kernel)
    {
        tensors.Add(TestTensor.Generic(name + ".weight", outChannels, inChannels, kernel));
        tensors.Add(TestTensor.Generic(name + ".bias", outChannels));
    }

    /// <summary>Snake parameters: alpha 0, 1, 0, 1, ... and beta 0, -30, 0, -30, ...</summary>
    private static void AddSnake(List<TestTensor> tensors, string prefix, int channels)
    {
        var alpha = new float[channels];
        var beta = new float[channels];
        for (int i = 0; i < channels; i++)
        {
            alpha[i] = i % 2;
            beta[i] = i % 2 == 0 ? 0f : -30f;
        }

        tensors.Add(new TestTensor(prefix + ".alpha", new long[] { channels }, alpha));
        tensors.Add(new TestTensor(prefix + ".beta", new long[] { channels }, beta));
    }

    private static float[] Identity(int size, float scale)
    {
        var values = new float[size * size];
        for (int i = 0; i < size; i++)
        {
            values[i * size + i] = scale;
        }

        return values;
    }

    private static float[] Filled(int count, float value)
    {
        var values = new float[count];
        Array.Fill(values, value);
        return values;
    }

    private static void WriteSafetensors(string path, List<TestTensor> tensors, bool bfloat16)
    {
        using var data = new MemoryStream();
        using var header = new MemoryStream();
        using (var json = new Utf8JsonWriter(header))
        {
            json.WriteStartObject();
            json.WriteStartObject("__metadata__");
            json.WriteString("format", "pt");
            json.WriteEndObject();
            foreach (TestTensor tensor in tensors)
            {
                long start = data.Length;
                foreach (float value in tensor.Values)
                {
                    if (bfloat16)
                    {
                        ushort bits = (ushort)(BitConverter.SingleToUInt32Bits(value) >> 16);
                        data.Write(BitConverter.GetBytes(bits));
                    }
                    else
                    {
                        data.Write(BitConverter.GetBytes(value));
                    }
                }

                json.WriteStartObject(tensor.Name);
                json.WriteString("dtype", bfloat16 ? "BF16" : "F32");
                json.WriteStartArray("shape");
                foreach (long dimension in tensor.Shape)
                {
                    json.WriteNumberValue(dimension);
                }

                json.WriteEndArray();
                json.WriteStartArray("data_offsets");
                json.WriteNumberValue(start);
                json.WriteNumberValue(data.Length);
                json.WriteEndArray();
                json.WriteEndObject();
            }

            json.WriteEndObject();
        }

        using var file = new FileStream(path, FileMode.Create, FileAccess.Write);
        file.Write(BitConverter.GetBytes((ulong)header.Length));
        header.WriteTo(file);
        data.WriteTo(file);
    }

    /// <summary>One tensor of the test checkpoint.</summary>
    internal sealed class TestTensor
    {
        internal TestTensor(string name, long[] shape, float[] values)
        {
            Name = name;
            Shape = shape;
            Values = values;
        }

        internal string Name { get; }

        internal long[] Shape { get; }

        internal float[] Values { get; }

        internal static TestTensor Generic(string name, params long[] shape)
        {
            long count = 1;
            foreach (long dimension in shape)
            {
                count *= dimension;
            }

            var values = new float[count];
            for (long i = 0; i < count; i++)
            {
                values[i] = Value(name, i);
            }

            return new TestTensor(name, shape, values);
        }
    }
}
