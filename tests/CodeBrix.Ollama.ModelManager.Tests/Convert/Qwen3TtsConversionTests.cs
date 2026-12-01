using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using SilverAssertions;
using Xunit;

namespace CodeBrix.Ollama.ModelManager.Tests;

/// <summary>
/// Covers the Qwen3-TTS conversion on tiny synthetic checkpoints of both shapes - Base, with a speaker encoder,
/// and VoiceDesign, without one: the key-values and tensors of the backbone and of the projector, in the engine
/// converter's order, the transforms with values worked out by hand, the types the engine's converter forces, and
/// what it refuses.
/// </summary>
/// <remarks>
/// The expected key orders, names and types are the ones the engine's own converter (conversion/qwen3tts.py at
/// b12891) writes for the published Base checkpoint - which the live comparison in the maintainer notes
/// confirmed tensor for tensor - scaled down to the test checkpoint's dimensions.
/// </remarks>
public sealed class Qwen3TtsConversionTests
{
    private static readonly string[] BackboneKeys =
    {
        "general.architecture", "general.type", "general.sampling.top_k", "general.sampling.top_p",
        "general.sampling.temp", "general.sampling.penalty_repeat", "qwen3tts.block_count", "qwen3tts.context_length",
        "qwen3tts.embedding_length", "qwen3tts.feed_forward_length", "qwen3tts.attention.head_count",
        "qwen3tts.attention.head_count_kv", "qwen3tts.rope.dimension_sections", "qwen3tts.rope.freq_base",
        "qwen3tts.attention.layer_norm_rms_epsilon", "qwen3tts.attention.key_length",
        "qwen3tts.attention.value_length", "general.file_type", "tokenizer.ggml.suppress_tokens",
        "tokenizer.ggml.eos_token_id", "tokenizer.ggml.add_eos_token", "general.quantization_version",
        "tokenizer.ggml.model", "tokenizer.ggml.pre", "tokenizer.ggml.tokens", "tokenizer.ggml.token_type",
        "tokenizer.ggml.merges", "tokenizer.ggml.add_bos_token", "tokenizer.ggml.clean_spaces"
    };

    private static readonly string[] GenerationKeys =
    {
        "clip.has_gen_audio_encoder", "clip.gen.audio.projector_type", "clip.gen.audio.projection_dim",
        "clip.gen.audio.embedding_length", "clip.gen.audio.feed_forward_length", "clip.gen.audio.block_count",
        "clip.gen.audio.attention.head_count", "clip.gen.audio.attention.head_count_kv",
        "clip.gen.audio.attention.layer_norm_epsilon", "general.quantization_version"
    };

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task ConvertAsync_writes_the_backbone_keys_in_the_engine_converters_order(bool withSpeakerEncoder)
    {
        //Arrange
        using var checkpoint = new Qwen3TtsTestCheckpoint(withSpeakerEncoder);

        //Act
        Converted converted = await ConvertAsync(checkpoint);

        //Assert
        GgufMetadata backbone = converted.Backbone;
        WithoutDescriptions(backbone).Should().BeEquivalentTo(BackboneKeys, options => options.WithStrictOrdering());
        DescriptionsSitBetween(backbone, "general.sampling.penalty_repeat", "qwen3tts.block_count");
        backbone.GetString("general.license").Should().Be("apache-2.0");
        backbone.Architecture.Should().Be("qwen3tts");
        backbone.Kind.Should().Be("model");
        backbone.GetValue("general.sampling.top_k").RawValue.Should().Be(50);
        backbone.GetValue("general.sampling.temp").RawValue.Should().Be(0.9f);
        backbone.GetValue("general.sampling.penalty_repeat").RawValue.Should().Be(1.05f);
        backbone.GetUInt64("block_count").Should().Be(1UL);
        backbone.GetUInt64("context_length").Should().Be(64UL);
        backbone.GetUInt64("embedding_length").Should().Be(4UL);
        backbone.GetUInt64("feed_forward_length").Should().Be(8UL);
        backbone.GetUInt64("attention.head_count").Should().Be(2UL);
        backbone.GetUInt64("attention.head_count_kv").Should().Be(1UL);
        backbone.GetValue("rope.dimension_sections").ArrayElementType.Should().Be(GgufValueType.Int32);
        backbone.GetValue("rope.dimension_sections").AsInt64Array().Should()
            .BeEquivalentTo(new long[] { 1, 0, 0, 0 }, options => options.WithStrictOrdering());
        backbone.GetValue("rope.freq_base").RawValue.Should().Be(1000000f);
        backbone.GetValue("attention.layer_norm_rms_epsilon").RawValue.Should().Be(1e-6f);
        backbone.GetUInt64("attention.key_length").Should().Be(2UL);
        backbone.GetUInt64("general.file_type").Should().Be(32UL);
        backbone.GetString("tokenizer.ggml.model").Should().Be("gpt2");
        backbone.GetString("tokenizer.ggml.pre").Should().Be("qwen2");
        backbone.GetBool("tokenizer.ggml.add_bos_token", true).Should().BeFalse();
        backbone.GetBool("tokenizer.ggml.add_eos_token", true).Should().BeFalse();
        backbone.GetBool("tokenizer.ggml.clean_spaces", true).Should().BeFalse();
        backbone.Has("tokenizer.chat_template").Should().BeFalse();
        backbone.Has("tokenizer.ggml.add_space_prefix").Should().BeFalse();
        backbone.GetValue("tokenizer.ggml.merges").AsStringArray().Should()
            .BeEquivalentTo(new[] { "Ġ Ġ", "a b", "ab c" }, options => options.WithStrictOrdering());
    }

    [Fact]
    public async Task ConvertAsync_ends_generation_on_the_codec_end_of_speech_and_suppresses_the_codec_tail()
    {
        //Arrange
        using var checkpoint = new Qwen3TtsTestCheckpoint(false);
        const long endOfSpeech = Qwen3TtsTestCheckpoint.TextVocabulary + Qwen3TtsTestCheckpoint.CodecEndOfSpeech;
        const long vocabulary = Qwen3TtsTestCheckpoint.TextVocabulary + Qwen3TtsTestCheckpoint.CodecVocabulary;

        //Act
        Converted converted = await ConvertAsync(checkpoint);

        //Assert
        converted.Backbone.GetUInt64("tokenizer.ggml.eos_token_id").Should().Be((ulong)endOfSpeech);
        GgufValue suppressed = converted.Backbone.GetValue("tokenizer.ggml.suppress_tokens");
        suppressed.ArrayElementType.Should().Be(GgufValueType.Int32);
        long[] expected = Enumerable.Range((int)(vocabulary - 1024), 1024).Select(id => (long)id)
            .Where(id => id != endOfSpeech).ToArray();
        suppressed.AsInt64Array().Should().BeEquivalentTo(expected, options => options.WithStrictOrdering());
    }

    [Fact]
    public async Task ConvertAsync_extends_the_vocabulary_with_named_codec_tokens_after_the_text_tokens()
    {
        //Arrange
        using var checkpoint = new Qwen3TtsTestCheckpoint(false);

        //Act
        Converted converted = await ConvertAsync(checkpoint);

        //Assert
        string[] tokens = converted.Backbone.GetValue("tokenizer.ggml.tokens").AsStringArray();
        long[] types = converted.Backbone.GetValue("tokenizer.ggml.token_type").AsInt64Array();
        tokens.Should().HaveCount(Qwen3TtsTestCheckpoint.TextVocabulary + Qwen3TtsTestCheckpoint.CodecVocabulary);
        types.Should().HaveCount(tokens.Length);

        // vocab.json, then the added tokens tokenizer_config.json lists past it, then one placeholder.
        tokens[0].Should().Be("a");
        types[0].Should().Be((long)GgufTokenType.Normal);
        tokens[12].Should().Be("<|im_start|>");
        types[12].Should().Be((long)GgufTokenType.Control);
        tokens[13].Should().Be("<tool_call>");
        types[13].Should().Be((long)GgufTokenType.UserDefined);
        tokens[14].Should().Be("<|fim_prefix|>");
        types[14].Should().Be((long)GgufTokenType.Control, "an added token shaped <|...|> is control even when not special");
        tokens[15].Should().Be("[PAD15]");
        types[15].Should().Be((long)GgufTokenType.Unused);

        // Codec rows: <|codec_N|> unless a talker_config *_id names the row.
        const int text = Qwen3TtsTestCheckpoint.TextVocabulary;
        tokens[text + 0].Should().Be("<|codec_0|>");
        tokens[text + 1023].Should().Be("<|codec_1023|>");
        tokens[text + 1024].Should().Be("<|codec_language_english|>");
        tokens[text + 1025].Should().Be("<|codec_language_chinese|>");
        tokens[text + 1030].Should().Be("<|codec_pad|>");
        tokens[text + 1031].Should().Be("<|codec_bos|>");
        tokens[text + 1032].Should().Be("<|codec_eos_token|>");
        tokens[text + 1033].Should().Be("<|codec_think|>");
        tokens[text + 1034].Should().Be("<|codec_nothink|>");
        tokens[text + 1035].Should().Be("<|codec_think_bos|>");
        tokens[text + 1036].Should().Be("<|codec_think_eos|>");
        tokens[text + 1039].Should().Be("<|codec_1039|>");
        types.Skip(text).Should().OnlyContain(type => type == (long)GgufTokenType.Control);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task ConvertAsync_writes_the_backbone_tensors_in_the_engine_converters_order(bool withSpeakerEncoder)
    {
        //Arrange
        using var checkpoint = new Qwen3TtsTestCheckpoint(withSpeakerEncoder);
        string[] expected =
        {
            "output.weight [4,1040] BF16",
            "blk.0.attn_norm.weight [4] F32",
            "blk.0.ffn_down.weight [8,4] BF16",
            "blk.0.ffn_gate.weight [4,8] BF16",
            "blk.0.ffn_up.weight [4,8] BF16",
            "blk.0.ffn_norm.weight [4] F32",
            "blk.0.attn_k_norm.weight [2] F32",
            "blk.0.attn_k.weight [4,2] BF16",
            "blk.0.attn_output.weight [4,4] BF16",
            "blk.0.attn_q_norm.weight [2] F32",
            "blk.0.attn_q.weight [4,4] BF16",
            "blk.0.attn_v.weight [4,2] BF16",
            "output_norm.weight [4] F32",
            "token_embd.weight [4,1056] BF16",
        };

        //Act
        Converted converted = await ConvertAsync(checkpoint);

        //Assert
        Inventory(converted.Backbone).Should().BeEquivalentTo(expected, options => options.WithStrictOrdering());
        converted.Result.TensorCount.Should().Be(expected.Length);
        converted.Result.Architecture.Should().Be(CheckpointArchitecture.Qwen3Tts);
        converted.Result.TypeWritten.Should().Be(GgufOutputType.BF16);
        converted.Result.OutputBytes.Should().Be(converted.BackboneBytes.Length);
        converted.Result.ProjectorBytes.Should().Be(converted.ProjectorBytes.Length);
        converted.Result.ProjectorTensorCount.Should().Be(converted.Projector.Tensors.Count);
    }

    [Fact]
    public async Task ConvertAsync_folds_the_text_projection_into_the_token_embedding_and_appends_the_codec_rows()
    {
        //Arrange - fc1 is the identity with no bias and fc2 doubles and adds one, so a row e becomes 2 silu(e) + 1:
        //  e = 0  ->  1                         (bfloat16 1)
        //  e = 1  ->  2 * 0.7310586 + 1 = 2.4621172   (bfloat16 2.46875, the nearest step of 1/64)
        //  e = -1 ->  2 * -0.2689414 + 1 = 0.4621172  (bfloat16 0.462890625, the nearest step of 1/512)
        using var checkpoint = new Qwen3TtsTestCheckpoint(false);

        //Act
        Converted converted = await ConvertAsync(checkpoint);

        //Assert
        float[] table = converted.Floats(converted.Backbone, converted.BackboneBytes, "token_embd.weight");
        table.Should().HaveCount((Qwen3TtsTestCheckpoint.TextVocabulary + Qwen3TtsTestCheckpoint.CodecVocabulary) * 4);
        table.Take(4).Should().OnlyContain(value => value == 1f);
        table.Skip(4).Take(4).Should().OnlyContain(value => value == 2.46875f);
        table.Skip(8).Take(4).Should().OnlyContain(value => value == 0.462890625f);

        int codecStart = Qwen3TtsTestCheckpoint.TextVocabulary * 4;
        for (int i = 0; i < Qwen3TtsTestCheckpoint.CodecVocabulary * 4; i++)
        {
            table[codecStart + i].Should().Be(Qwen3TtsTestCheckpoint.Value("talker.model.codec_embedding.weight", i));
        }
    }

    [Fact]
    public async Task ConvertAsync_computes_the_fold_in_single_precision_when_asked_for_f32()
    {
        //Arrange
        using var checkpoint = new Qwen3TtsTestCheckpoint(false);

        //Act
        Converted converted = await ConvertAsync(checkpoint, new ConvertOptions { OutputType = GgufOutputType.F32 });

        //Assert
        converted.Result.TypeWritten.Should().Be(GgufOutputType.F32);
        float[] table = converted.Floats(converted.Backbone, converted.BackboneBytes, "token_embd.weight");
        for (int row = 0; row < Qwen3TtsTestCheckpoint.TextVocabulary; row++)
        {
            for (int column = 0; column < 4; column++)
            {
                double e = row switch
                {
                    0 => 0,
                    1 => 1,
                    2 => -1,
                    _ => Qwen3TtsTestCheckpoint.Value("talker.model.text_embedding.weight", row * 4 + column),
                };
                double expected = 2 * (e / (1 + Math.Exp(-e))) + 1;
                table[row * 4 + column].Should().BeApproximately((float)expected, 1e-6f);
            }
        }
    }

    [Fact]
    public async Task ConvertAsync_writes_a_generation_only_projector_for_a_checkpoint_with_no_speaker_encoder()
    {
        //Arrange
        using var checkpoint = new Qwen3TtsTestCheckpoint(false);
        var expectedKeys = new List<string>
        {
            "general.architecture", "general.type", "general.sampling.top_k", "general.sampling.top_p",
            "general.sampling.temp", "general.sampling.penalty_repeat", "general.file_type", "clip.has_audio_encoder"
        };
        expectedKeys.AddRange(GenerationKeys);

        //Act
        Converted converted = await ConvertAsync(checkpoint);

        //Assert
        GgufMetadata projector = converted.Projector;
        WithoutDescriptions(projector).Should().BeEquivalentTo(expectedKeys, options => options.WithStrictOrdering());
        DescriptionsSitBetween(projector, "general.sampling.penalty_repeat", "general.file_type");
        projector.Architecture.Should().Be("clip");
        projector.Kind.Should().Be("mmproj");
        projector.GetBool("has_audio_encoder", true).Should().BeFalse();
        projector.GetBool("has_gen_audio_encoder").Should().BeTrue();
        projector.GetString("gen.audio.projector_type").Should().Be("qwen3tts_gen");
        projector.GetUInt64("gen.audio.projection_dim").Should().Be(4UL);
        projector.GetUInt64("gen.audio.embedding_length").Should().Be(4UL);
        projector.GetUInt64("gen.audio.feed_forward_length").Should().Be(8UL);
        projector.GetUInt64("gen.audio.block_count").Should().Be(1UL);
        projector.GetUInt64("gen.audio.attention.head_count").Should().Be(2UL);
        projector.GetUInt64("gen.audio.attention.head_count_kv").Should().Be(1UL);
        projector.GetValue("gen.audio.attention.layer_norm_epsilon").RawValue.Should().Be(1e-6f);
        projector.Tensors.Should().NotContain(tensor => tensor.Name.StartsWith("a.conv1d.", StringComparison.Ordinal)
            || tensor.Name.StartsWith("a.blk.", StringComparison.Ordinal)
            || tensor.Name.StartsWith("mm.a.", StringComparison.Ordinal)
            || tensor.Name.StartsWith("a.asp_", StringComparison.Ordinal)
            || tensor.Name == "a.conv_out.weight"
            || tensor.Name.StartsWith("a.seanet.", StringComparison.Ordinal)
            || tensor.Name.StartsWith("a.downsample.", StringComparison.Ordinal)
            || tensor.Name.StartsWith("a.gen.enc.", StringComparison.Ordinal));
    }

    [Fact]
    public async Task ConvertAsync_writes_the_speaker_and_reference_encoders_into_a_base_projector()
    {
        //Arrange
        using var checkpoint = new Qwen3TtsTestCheckpoint(true);
        var expectedKeys = new List<string>
        {
            "general.architecture", "general.type", "general.sampling.top_k", "general.sampling.top_p",
            "general.sampling.temp", "general.sampling.penalty_repeat", "general.file_type", "clip.has_audio_encoder",
            "clip.audio.projector_type", "clip.audio.projection_dim", "clip.audio.num_mel_bins",
            "clip.audio.block_count", "clip.audio.embedding_length", "clip.audio.attention.head_count",
            "clip.audio.feed_forward_length", "clip.audio.attention.layer_norm_epsilon"
        };
        expectedKeys.AddRange(GenerationKeys);

        //Act
        Converted converted = await ConvertAsync(checkpoint);

        //Assert
        GgufMetadata projector = converted.Projector;
        WithoutDescriptions(projector).Should().BeEquivalentTo(expectedKeys, options => options.WithStrictOrdering());
        projector.GetBool("has_audio_encoder").Should().BeTrue();
        projector.GetString("audio.projector_type").Should().Be("qwen3tts_spkenc");
        projector.GetUInt64("audio.projection_dim").Should().Be(4UL);
        projector.GetUInt64("audio.num_mel_bins").Should().Be(128UL);
        projector.GetUInt64("audio.block_count").Should().Be(3UL);

        List<string> names = projector.Tensors.Select(tensor => tensor.Name).ToList();
        names.Should().Contain(new[]
        {
            "a.conv1d.0.weight", "a.conv1d.0.bias", "a.blk.1.conv_pw1.weight", "a.blk.3.conv_pw2.bias",
            "a.blk.2.se_conv1.weight", "a.blk.2.se_conv2.weight", "a.blk.1.res2.0.weight", "a.blk.3.res2.1.bias",
            "a.conv_out.weight", "a.asp_attn.weight", "a.asp_tdnn.weight", "mm.a.fc.weight", "mm.a.fc.bias",
            "a.seanet.conv_in.weight", "a.seanet.blk.0.res_conv1.bias", "a.downsample.conv.weight",
            "a.gen.enc.tfm.blk.0.attn_q.weight", "a.gen.enc.quant.rest.codebook.weight"
        });
        Tensor(projector, "mm.a.fc.weight").Should().Be("mm.a.fc.weight [1,24,4] BF16");
        Tensor(projector, "a.blk.1.res2.0.weight").Should().Be("a.blk.1.res2.0.weight [3,2,2] BF16");
        Tensor(projector, "a.blk.1.res2.0.bias").Should().Be("a.blk.1.res2.0.bias [2] F32");

        // The reference encoder follows the decoder and precedes the checkpoint's own tensors, the speaker
        // encoder's first among them because "speaker_encoder." sorts before "talker.".
        names.IndexOf("a.gen.wav.dac.post_conv.bias").Should().Be(names.IndexOf("a.seanet.conv_in.weight") - 1);
        names.IndexOf("a.gen.enc.quant.rest.codebook.weight").Should().Be(names.IndexOf("a.asp_attn.bias") - 1);
        names.IndexOf("mm.a.fc.weight").Should().BeLessThan(names.IndexOf("a.gen.code.head.weight"));
    }

    [Fact]
    public async Task ConvertAsync_writes_the_projector_in_the_engine_converters_order()
    {
        //Arrange
        using var checkpoint = new Qwen3TtsTestCheckpoint(false);

        //Act
        Converted converted = await ConvertAsync(checkpoint);

        //Assert - the decoder in generation order, then the checkpoint's tensors in name order with each stack
        //written where its last member falls: lm_head.9 is the last head and codec_embedding.9 the last table.
        List<string> names = converted.Projector.Tensors.Select(tensor => tensor.Name).ToList();
        names.Take(9).Should().BeEquivalentTo(new[]
        {
            "a.gen.wav.quant.first.in_proj.weight", "a.gen.wav.quant.first.out_proj.weight",
            "a.gen.wav.quant.first.codebook.weight", "a.gen.wav.quant.rest.in_proj.weight",
            "a.gen.wav.quant.rest.out_proj.weight", "a.gen.wav.quant.rest.codebook.weight",
            "a.gen.wav.pre_conv.weight", "a.gen.wav.pre_conv.bias", "a.gen.wav.tfm.in_proj.weight"
        }, options => options.WithStrictOrdering());
        names.TakeLast(17).Should().BeEquivalentTo(new[]
        {
            "a.gen.code.head.weight", "a.gen.code.embd.weight",
            "a.gen.code.blk.0.ln1.weight", "a.gen.code.blk.0.ffn_down.weight", "a.gen.code.blk.0.ffn_gate.weight",
            "a.gen.code.blk.0.ffn_up.weight", "a.gen.code.blk.0.ln2.weight", "a.gen.code.blk.0.attn_k_norm.weight",
            "a.gen.code.blk.0.attn_k.weight", "a.gen.code.blk.0.attn_out.weight",
            "a.gen.code.blk.0.attn_q_norm.weight", "a.gen.code.blk.0.attn_q.weight", "a.gen.code.blk.0.attn_v.weight",
            "a.gen.code.output_norm.weight", "a.gen.code.proj_in.bias", "a.gen.code.proj_in.weight",
            "a.gen.code.out_embd.weight"
        }, options => options.WithStrictOrdering());
        names.Should().Contain("a.gen.wav.dac.blk.1.res.2.conv2.bias");
        names.Should().Contain("a.gen.wav.up.blk.0.gamma");
        names.IndexOf("a.gen.wav.dac.post_snake.alpha").Should().Be(names.IndexOf("a.gen.wav.dac.blk.1.res.2.conv2.bias") + 1);
        names.Should().OnlyHaveUniqueItems();
    }

    [Fact]
    public async Task ConvertAsync_forces_the_types_the_engine_converter_forces()
    {
        //Arrange
        using var checkpoint = new Qwen3TtsTestCheckpoint(true);

        //Act
        Converted converted = await ConvertAsync(checkpoint);

        //Assert
        GgufMetadata projector = converted.Projector;
        Tensor(projector, "a.gen.wav.pre_conv.weight").Should().Be("a.gen.wav.pre_conv.weight [3,4,8] F16");
        Tensor(projector, "a.gen.wav.pre_conv.bias").Should().Be("a.gen.wav.pre_conv.bias [8] F32");
        Tensor(projector, "a.gen.wav.dac.entry.weight").Should().Be("a.gen.wav.dac.entry.weight [7,8,8] F16");
        Tensor(projector, "a.gen.wav.dac.post_conv.weight").Should().Be("a.gen.wav.dac.post_conv.weight [7,2,1] F16");
        Tensor(projector, "a.gen.wav.up.blk.0.dwconv.weight").Should().Be("a.gen.wav.up.blk.0.dwconv.weight [7,1,8] F16");
        Tensor(projector, "a.gen.wav.dac.blk.0.res.1.conv1.weight").Should().Be("a.gen.wav.dac.blk.0.res.1.conv1.weight [7,4,4] F16");
        Tensor(projector, "a.gen.wav.dac.blk.1.res.0.conv2.weight").Should().Be("a.gen.wav.dac.blk.1.res.0.conv2.weight [1,2,2] F16");
        Tensor(projector, "a.gen.wav.up.blk.0.conv.weight").Should().Be("a.gen.wav.up.blk.0.conv.weight [2,8,8] F32");
        Tensor(projector, "a.gen.wav.dac.blk.0.conv.weight").Should().Be("a.gen.wav.dac.blk.0.conv.weight [4,4,8] F32");
        Tensor(projector, "a.gen.wav.up.blk.0.pw1.weight").Should().Be("a.gen.wav.up.blk.0.pw1.weight [8,16] BF16");
        Tensor(projector, "a.gen.wav.up.blk.0.gamma").Should().Be("a.gen.wav.up.blk.0.gamma [8] F32");
        Tensor(projector, "a.gen.wav.tfm.blk.0.ls1.weight").Should().Be("a.gen.wav.tfm.blk.0.ls1.weight [4] F32");
        Tensor(projector, "a.gen.wav.tfm.blk.0.attn_q.weight").Should().Be("a.gen.wav.tfm.blk.0.attn_q.weight [4,8] BF16");
        Tensor(projector, "a.gen.code.blk.0.ffn_down.weight").Should().Be("a.gen.code.blk.0.ffn_down.weight [8,4] F32");
        Tensor(projector, "a.gen.code.blk.0.ffn_up.weight").Should().Be("a.gen.code.blk.0.ffn_up.weight [4,8] BF16");
        Tensor(projector, "a.gen.code.proj_in.bias").Should().Be("a.gen.code.proj_in.bias [4] F32");
        Tensor(projector, "a.seanet.conv_in.weight").Should().Be("a.seanet.conv_in.weight [7,1,2] F32");
        Tensor(projector, "a.downsample.conv.weight").Should().Be("a.downsample.conv.weight [4,4,4] F32");
        Tensor(projector, "a.gen.enc.tfm.blk.0.attn_q.weight").Should().Be("a.gen.enc.tfm.blk.0.attn_q.weight [4,4] F16");
        Tensor(projector, "a.gen.enc.tfm.blk.0.ln1.weight").Should().Be("a.gen.enc.tfm.blk.0.ln1.weight [4] F32");
        Tensor(projector, "a.gen.enc.quant.first.in_proj.weight").Should().Be("a.gen.enc.quant.first.in_proj.weight [4,2] F32");
        Tensor(projector, "a.gen.enc.quant.rest.codebook.weight").Should().Be("a.gen.enc.quant.rest.codebook.weight [2,4,15] F32");
    }

    [Fact]
    public async Task ConvertAsync_folds_each_codebook_by_its_clamped_usage()
    {
        //Arrange - sums [2, 4], [1, 3], [0.5, 0.25], [3 + i, 6] over usage 2, 0.5, 0 (clamped to 1e-5) and 3.
        using var checkpoint = new Qwen3TtsTestCheckpoint(false);

        //Act
        Converted bf16 = await ConvertAsync(checkpoint);
        Converted f32 = await ConvertAsync(checkpoint, new ConvertOptions { OutputType = GgufOutputType.F32 });

        //Assert
        Tensor(bf16.Projector, "a.gen.wav.quant.first.codebook.weight").Should()
            .Be("a.gen.wav.quant.first.codebook.weight [2,4] BF16");
        Tensor(bf16.Projector, "a.gen.wav.quant.rest.codebook.weight").Should()
            .Be("a.gen.wav.quant.rest.codebook.weight [2,4,15] BF16");

        // 50000 and 25000 in bfloat16 are 49920 and 24960: eight significant bits.
        bf16.Floats(bf16.Projector, bf16.ProjectorBytes, "a.gen.wav.quant.first.codebook.weight").Should()
            .BeEquivalentTo(new[] { 1f, 2f, 2f, 6f, 49920f, 24960f, 1f, 2f }, options => options.WithStrictOrdering());

        float[] exact = f32.Floats(f32.Projector, f32.ProjectorBytes, "a.gen.wav.quant.first.codebook.weight");
        exact[4].Should().BeApproximately(50000f, 0.01f);
        exact[5].Should().BeApproximately(25000f, 0.01f);

        float[] rest = f32.Floats(f32.Projector, f32.ProjectorBytes, "a.gen.wav.quant.rest.codebook.weight");
        rest.Should().HaveCount(15 * 8);
        for (int i = 0; i < 15; i++)
        {
            rest[i * 8 + 6].Should().Be((3f + i) / 3f);
            rest[i * 8 + 7].Should().Be(2f);
        }
    }

    [Fact]
    public async Task ConvertAsync_folds_the_snake_parameters()
    {
        //Arrange - alpha 0, 1 and beta 0, -30: exp(0) = 1, exp(1) = e, 1 / (exp(0) + 1e-9) = 1 in single precision,
        //and 1 / (exp(-30) + 1e-9) = 1 / (9.3576e-14 + 1e-9), where the 1e-9 is most of the divisor.
        using var checkpoint = new Qwen3TtsTestCheckpoint(false);

        //Act
        Converted converted = await ConvertAsync(checkpoint);

        //Assert
        float[] alpha = converted.Floats(converted.Projector, converted.ProjectorBytes, "a.gen.wav.dac.blk.0.snake.alpha");
        float[] beta = converted.Floats(converted.Projector, converted.ProjectorBytes, "a.gen.wav.dac.blk.0.snake.beta");
        Tensor(converted.Projector, "a.gen.wav.dac.blk.0.snake.alpha").Should().Be("a.gen.wav.dac.blk.0.snake.alpha [8] F32");
        alpha[0].Should().Be(1f);
        alpha[1].Should().BeApproximately(2.7182817f, 1e-6f);
        beta[0].Should().Be(1f);
        beta[1].Should().BeApproximately((float)(1 / (Math.Exp(-30) + 1e-9)), 1000f);
        beta[1].Should().BeLessThan(1e9f);
    }

    [Fact]
    public async Task ConvertAsync_stacks_the_code_predictor_tables_and_squeezes_the_quantizer_projections()
    {
        //Arrange - code-predictor table i is filled with i / 8 and head i with -i / 8.
        using var checkpoint = new Qwen3TtsTestCheckpoint(false);

        //Act
        Converted converted = await ConvertAsync(checkpoint);

        //Assert
        GgufMetadata projector = converted.Projector;
        Tensor(projector, "a.gen.code.embd.weight").Should().Be("a.gen.code.embd.weight [4,8,15] BF16");
        Tensor(projector, "a.gen.code.head.weight").Should().Be("a.gen.code.head.weight [4,8,15] BF16");
        Tensor(projector, "a.gen.code.out_embd.weight").Should().Be("a.gen.code.out_embd.weight [4,1040] BF16");
        Tensor(projector, "a.gen.wav.quant.first.in_proj.weight").Should().Be("a.gen.wav.quant.first.in_proj.weight [4,2] BF16");
        Tensor(projector, "a.gen.wav.quant.rest.out_proj.weight").Should().Be("a.gen.wav.quant.rest.out_proj.weight [2,4] BF16");

        float[] tables = converted.Floats(projector, converted.ProjectorBytes, "a.gen.code.embd.weight");
        float[] heads = converted.Floats(projector, converted.ProjectorBytes, "a.gen.code.head.weight");
        for (int i = 0; i < 15; i++)
        {
            tables.Skip(i * 32).Take(32).Should().OnlyContain(value => value == i / 8f);
            heads.Skip(i * 32).Take(32).Should().OnlyContain(value => value == -i / 8f);
        }

        float[] projection = converted.Floats(projector, converted.ProjectorBytes, "a.gen.wav.quant.first.in_proj.weight");
        for (int i = 0; i < projection.Length; i++)
        {
            projection[i].Should().Be(Qwen3TtsTestCheckpoint.Value("decoder.quantizer.rvq_first.input_proj.weight", i));
        }
    }

    [Fact]
    public async Task ConvertAsync_writes_f16_weights_when_asked_and_keeps_the_forced_types()
    {
        //Arrange
        using var checkpoint = new Qwen3TtsTestCheckpoint(false);

        //Act
        Converted converted = await ConvertAsync(checkpoint, new ConvertOptions { OutputType = GgufOutputType.F16 });

        //Assert
        converted.Result.TypeWritten.Should().Be(GgufOutputType.F16);
        converted.Backbone.GetUInt64("general.file_type").Should().Be(1UL);
        converted.Projector.GetUInt64("general.file_type").Should().Be(1UL);
        Tensor(converted.Backbone, "token_embd.weight").Should().Be("token_embd.weight [4,1056] F16");
        Tensor(converted.Projector, "a.gen.code.blk.0.ffn_down.weight").Should().Be("a.gen.code.blk.0.ffn_down.weight [8,4] F32");
        Tensor(converted.Projector, "a.gen.wav.dac.blk.0.conv.weight").Should().Be("a.gen.wav.dac.blk.0.conv.weight [4,4,8] F32");
        Tensor(converted.Projector, "a.gen.code.embd.weight").Should().Be("a.gen.code.embd.weight [4,8,15] F16");
    }

    [Fact]
    public async Task ConvertAsync_refuses_an_activation_the_fold_does_not_implement()
    {
        //Arrange
        using var checkpoint = new Qwen3TtsTestCheckpoint(false);
        checkpoint.RewriteText("config.json", "\"hidden_act\": \"silu\",\n    \"hidden_size\": 4",
            "\"hidden_act\": \"gelu_new\",\n    \"hidden_size\": 4");

        //Act
        Func<Task> act = () => ConvertAsync(checkpoint);

        //Assert
        (await act.Should().ThrowAsync<NotSupportedException>()).Which.Message.Should().Contain("gelu_new");
    }

    [Fact]
    public async Task ConvertAsync_refuses_a_checkpoint_without_its_speech_tokenizer()
    {
        //Arrange
        using var checkpoint = new Qwen3TtsTestCheckpoint(false);
        File.Delete(Path.Combine(checkpoint.DirectoryPath, "speech_tokenizer", "config.json"));

        //Act
        Func<Task> act = () => ConvertAsync(checkpoint);

        //Assert
        (await act.Should().ThrowAsync<CheckpointFormatException>()).Which.Message.Should().Contain("speech_tokenizer");
    }

    [Fact]
    public void ResolveArchitecture_reads_qwen3_tts_from_the_configuration_and_refuses_it_for_another()
    {
        //Arrange
        HuggingFaceConfig qwen = HuggingFaceConfig.Parse(
            System.Text.Encoding.UTF8.GetBytes("{\"architectures\": [\"Qwen3TTSForConditionalGeneration\"]}"), "config.json");
        HuggingFaceConfig llama = HuggingFaceConfig.Parse(
            System.Text.Encoding.UTF8.GetBytes("{\"architectures\": [\"LlamaForCausalLM\"]}"), "config.json");

        //Act
        CheckpointArchitecture automatic = GgufConversion.ResolveArchitecture(qwen, CheckpointArchitecture.Auto);
        CheckpointArchitecture named = GgufConversion.ResolveArchitecture(qwen, CheckpointArchitecture.Qwen3Tts);
        CheckpointArchitecture other = GgufConversion.ResolveArchitecture(llama, CheckpointArchitecture.Auto);
        Action wrong = () => GgufConversion.ResolveArchitecture(llama, CheckpointArchitecture.Qwen3Tts);

        //Assert
        automatic.Should().Be(CheckpointArchitecture.Qwen3Tts);
        named.Should().Be(CheckpointArchitecture.Qwen3Tts);
        other.Should().Be(CheckpointArchitecture.Llama);
        wrong.Should().Throw<NotSupportedException>().Which.Message.Should().Contain("LlamaForCausalLM");
    }

    private static async Task<Converted> ConvertAsync(Qwen3TtsTestCheckpoint checkpoint, ConvertOptions options = null)
    {
        using var backbone = new MemoryStream();
        using var projector = new MemoryStream();
        ConvertResult result = await Qwen3TtsConversion.ConvertAsync(checkpoint.DirectoryPath, backbone, projector,
            options ?? new ConvertOptions(), null, TestContext.Current.CancellationToken);
        var read = new GgufReadOptions { MaxArraySize = -1 };
        byte[] backboneBytes = backbone.ToArray();
        byte[] projectorBytes = projector.ToArray();
        GgufMetadata backboneMetadata = await GgufMetadata.ReadAsync(new MemoryStream(backboneBytes), read,
            TestContext.Current.CancellationToken);
        GgufMetadata projectorMetadata = await GgufMetadata.ReadAsync(new MemoryStream(projectorBytes), read,
            TestContext.Current.CancellationToken);
        return new Converted(result, backboneMetadata, backboneBytes, projectorMetadata, projectorBytes);
    }

    /// <summary>
    /// Whether a key is one of the descriptive <c>general.*</c> keys - name, size class, licence, tags and the
    /// like - whose values the model card and the model identifier decide rather than the conversion.
    /// </summary>
    private static bool IsDescription(string key)
        => key.StartsWith("general.", StringComparison.Ordinal)
            && !key.StartsWith("general.sampling.", StringComparison.Ordinal)
            && key != "general.architecture" && key != "general.type" && key != "general.file_type"
            && key != "general.quantization_version";

    private static List<string> WithoutDescriptions(GgufMetadata metadata)
        => metadata.Keys.Where(key => !IsDescription(key)).ToList();

    private static void DescriptionsSitBetween(GgufMetadata metadata, string before, string after)
    {
        List<string> keys = metadata.Keys.ToList();
        List<int> positions = keys.Select((key, index) => (key, index)).Where(entry => IsDescription(entry.key))
            .Select(entry => entry.index).ToList();
        positions.Should().NotBeEmpty();
        keys.Should().Contain("general.name");
        positions.Should().OnlyContain(index => index > keys.IndexOf(before) && index < keys.IndexOf(after));
    }

    private static List<string> Inventory(GgufMetadata metadata)
        => metadata.Tensors.Select(Describe).ToList();

    private static string Tensor(GgufMetadata metadata, string name)
    {
        GgufTensorInfo tensor = metadata.GetTensor(name);
        return tensor == null ? "(missing " + name + ")" : Describe(tensor);
    }

    private static string Describe(GgufTensorInfo tensor)
        => tensor.Name + " [" + string.Join(",", tensor.Shape) + "] " + tensor.Type;

    private sealed class Converted
    {
        internal Converted(ConvertResult result, GgufMetadata backbone, byte[] backboneBytes, GgufMetadata projector,
            byte[] projectorBytes)
        {
            Result = result;
            Backbone = backbone;
            BackboneBytes = backboneBytes;
            Projector = projector;
            ProjectorBytes = projectorBytes;
        }

        internal ConvertResult Result { get; }

        internal GgufMetadata Backbone { get; }

        internal byte[] BackboneBytes { get; }

        internal GgufMetadata Projector { get; }

        internal byte[] ProjectorBytes { get; }

        internal float[] Floats(GgufMetadata metadata, byte[] file, string name)
        {
            GgufTensorInfo tensor = metadata.GetTensor(name);
            long start = metadata.TensorDataOffset + (long)tensor.Offset;
            var values = new float[tensor.ElementCount];
            for (long i = 0; i < values.LongLength; i++)
            {
                values[i] = tensor.Type switch
                {
                    GgufTensorType.F32 => BitConverter.ToSingle(file, (int)(start + i * 4)),
                    GgufTensorType.F16 => (float)BitConverter.ToHalf(file, (int)(start + i * 2)),
                    GgufTensorType.BF16 => BitConverter.UInt32BitsToSingle(
                        (uint)BitConverter.ToUInt16(file, (int)(start + i * 2)) << 16),
                    _ => throw new InvalidOperationException("Unexpected type " + tensor.Type),
                };
            }

            return values;
        }
    }
}
