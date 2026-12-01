using System;
using SilverAssertions;
using Xunit;

namespace CodeBrix.Ollama.ModelManager.Tests;

/// <summary>
/// Covers how a SNAC <c>config.json</c> is read: the way the publisher's <c>SNAC(**config)</c> reads it, with the
/// constructor's defaults for what it leaves out and a refusal for what the constructor does not take, and the
/// one decoder this export does not build - one with a local attention layer - refused rather than approximated.
/// </summary>
public sealed class SnacDecoderConfigTests
{
    [Fact]
    public void Parse_reads_the_24kHz_configuration()
    {
        //Act
        SnacDecoderConfig config = SnacDecoderConfig.Parse(SnacTestModel.Snac24kHzConfigJson, "config.json");

        //Assert
        config.SamplingRate.Should().Be(24000);
        config.EncoderDim.Should().Be(48);
        config.EncoderRates.Should().Equal(2, 4, 8, 8);
        config.LatentDim.Should().Be(768);
        config.DecoderDim.Should().Be(1024);
        config.DecoderRates.Should().Equal(8, 8, 4, 2);
        config.AttentionWindowSize.Should().BeNull();
        config.CodebookSize.Should().Be(4096);
        config.CodebookDim.Should().Be(8);
        config.VqStrides.Should().Equal(4, 2, 1);
        config.Noise.Should().BeTrue();
        config.Depthwise.Should().BeTrue();
        config.HopLength.Should().Be(512);
        config.UpsamplingFactor.Should().Be(512);
    }

    [Fact]
    public void Parse_takes_the_constructors_defaults_for_what_the_file_leaves_out()
    {
        //Act - the attention window is the one default this export cannot build, so the file states it.
        SnacDecoderConfig config = SnacDecoderConfig.Parse("{\"attn_window_size\": null}", "config.json");

        //Assert
        config.SamplingRate.Should().Be(44100);
        config.EncoderDim.Should().Be(64);
        config.EncoderRates.Should().Equal(3, 3, 7, 7);
        config.LatentDim.Should().Be(1024);
        config.DecoderDim.Should().Be(1536);
        config.DecoderRates.Should().Equal(7, 7, 3, 3);
        config.CodebookSize.Should().Be(4096);
        config.CodebookDim.Should().Be(8);
        config.VqStrides.Should().Equal(8, 4, 2, 1);
        config.Noise.Should().BeTrue();
        config.Depthwise.Should().BeTrue();
        config.HopLength.Should().Be(441);
    }

    [Fact]
    public void Parse_takes_a_latent_width_the_file_states()
    {
        //Act
        SnacDecoderConfig config = SnacDecoderConfig.Parse(
            SnacTestModel.TinyConfigJson.Replace("\"encoder_dim\": 2,", "\"encoder_dim\": 2, \"latent_dim\": 6,",
                StringComparison.Ordinal),
            "config.json");

        //Assert
        config.LatentDim.Should().Be(6);
    }

    [Theory]
    [InlineData("{\"attn_window_size\": 32}")]
    [InlineData("{}")]
    public void Parse_refuses_a_model_with_a_local_attention_layer(string json)
    {
        //Act
        Action act = () => SnacDecoderConfig.Parse(json, "hf.co/x/snac_44khz/config.json");

        //Assert
        act.Should().Throw<NotSupportedException>().Which.Message.Should().Contain("attn_window_size");
    }

    [Fact]
    public void Parse_refuses_a_key_the_constructor_does_not_take()
    {
        //Act
        Action act = () => SnacDecoderConfig.Parse(
            "{\"attn_window_size\": null, \"architectures\": [\"LlamaForCausalLM\"]}", "config.json");

        //Assert
        act.Should().Throw<CheckpointFormatException>().Which.Message.Should().Contain("\"architectures\"");
    }

    [Theory]
    [InlineData("{\"attn_window_size\": null, \"encoder_rates\": \"2\"}", "encoder_rates is not a list")]
    [InlineData("{\"attn_window_size\": null, \"noise\": 1}", "noise is not true or false")]
    [InlineData("{\"attn_window_size\": null, \"decoder_dim\": 1.5}", "decoder_dim is not a whole number")]
    [InlineData("{\"attn_window_size\": null, \"vq_strides\": []}", "vq_strides is empty")]
    [InlineData("{\"attn_window_size\": null, \"vq_strides\": [3, 2]}", "vq_strides[1]")]
    [InlineData("{\"attn_window_size\": null, \"codebook_size\": 0}", "codebook_size is 0")]
    [InlineData("{\"attn_window_size\": null, \"decoder_rates\": [7, 7, 3, 1], \"encoder_rates\": [7, 7, 3, 1]}",
        "decoder_rates[3] is 1")]
    [InlineData("{\"attn_window_size\": null, \"decoder_rates\": [7, 7, 3, 2]}", "multiply to 441")]
    [InlineData("{\"attn_window_size\": null, \"decoder_dim\": 8}", "leaves no channel")]
    [InlineData("{\"attn_window_size\": null, \"noise\": true, \"noise\": false}", "more than once")]
    [InlineData("[1, 2]", "not a JSON object")]
    [InlineData("{\"attn_window_size\": nul", "not valid JSON")]
    public void Parse_refuses_what_a_SNAC_model_cannot_declare(string json, string expected)
    {
        //Act
        Action act = () => SnacDecoderConfig.Parse(json, "config.json");

        //Assert
        act.Should().Throw<CheckpointFormatException>().Which.Message.Should().Contain(expected);
    }

    [Theory]
    [InlineData("")]
    [InlineData(null)]
    public void Parse_refuses_an_empty_file(string json)
    {
        //Act
        Action act = () => SnacDecoderConfig.Parse(json, "config.json");

        //Assert
        act.Should().Throw<CheckpointFormatException>();
    }
}
