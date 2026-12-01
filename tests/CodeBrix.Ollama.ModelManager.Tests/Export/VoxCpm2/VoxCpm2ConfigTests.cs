using System;
using System.Linq;
using System.Text.Json.Nodes;
using SilverAssertions;
using Xunit;

namespace CodeBrix.Ollama.ModelManager.Tests;

/// <summary>
/// Holds <see cref="VoxCpm2Config"/> to the publisher's own configuration classes: the published
/// <c>config.json</c> read value for value, the defaults pydantic gives the fields it leaves out, the overrides each
/// stack takes from <c>lm_config</c>, and every refusal - each a model the graphs would compute wrongly.
/// </summary>
public sealed class VoxCpm2ConfigTests
{
    [Fact]
    public void Parse_reads_the_published_configuration()
    {
        //Act
        VoxCpm2Config config = VoxCpm2Config.Parse(VoxCpm2TestModel.PublishedConfigJson, "config.json");

        //Assert
        config.VocabSize.Should().Be(73448);
        config.PatchSize.Should().Be(4);
        config.FeatureDim.Should().Be(64);
        config.FsqLatentDim.Should().Be(512);
        config.FsqScale.Should().Be(9);
        config.MaxLength.Should().Be(8192);
        config.AudioStartToken.Should().Be(101);
        config.LocalEncoderPositions.Should().Be(5);
        config.LocalDitPositions.Should().Be(11);

        Describe(config.BaseLm).Should().Be("base_lm 2048/6144 x28 16q/2kv x128 rope causal");
        Describe(config.ResidualLm).Should().Be("residual_lm 2048/6144 x8 16q/2kv x128 norope causal");
        Describe(config.LocalEncoder).Should().Be("feat_encoder.encoder 1024/4096 x12 16q/2kv x128 rope bidirectional");
        Describe(config.LocalDit).Should().Be(
            "feat_decoder.estimator.decoder 1024/4096 x12 16q/2kv x128 rope bidirectional");
        config.BaseLm.Epsilon.Should().Be(1e-5f);
        config.LocalDit.Epsilon.Should().Be(1e-5f);
        config.LocalEncoder.QueryWidth.Should().Be(2048);
        config.LocalEncoder.KeyValueWidth.Should().Be(256);
    }

    [Fact]
    public void Parse_reads_the_published_rotary_embedding_as_the_short_factors_at_unit_amplitude()
    {
        //Act
        VoxCpm2RopeConfig rope = VoxCpm2Config.Parse(VoxCpm2TestModel.PublishedConfigJson, "config.json").Rope;

        //Assert - 32768 is not longer than the original 32768, so the short factors apply and sqrt(1 + 0) is one.
        rope.Theta.Should().Be(10000);
        rope.ShortFactor.Should().HaveCount(64);
        rope.ShortFactor[0].Should().Be(0.9977997200264581);
        rope.ShortFactor[63].Should().Be(31.02392307921529);
        rope.UsesLongFactor.Should().BeFalse();
        rope.ScalingFactor.Should().Be(1.0);
    }

    [Fact]
    public void Parse_reads_the_published_audio_vae_with_its_defaults()
    {
        //Act
        VoxCpm2AudioVaeConfig vae = VoxCpm2Config.Parse(VoxCpm2TestModel.PublishedConfigJson, "config.json").AudioVae;

        //Assert
        vae.LatentDim.Should().Be(64);
        vae.DecoderDim.Should().Be(2048);
        vae.DecoderRates.Should().Equal(8, 6, 5, 2, 2, 2);
        vae.EncoderRates.Should().Equal(2, 5, 8, 8);
        vae.Depthwise.Should().BeTrue();
        vae.CondType.Should().Be("scale_bias");
        vae.SrBinBoundaries.Should().Equal(20000, 30000, 40000);
        vae.OutSampleRate.Should().Be(48000);
        vae.DecodeChunkSize.Should().Be(1920);
        vae.SampleRateIndex.Should().Be(3);
    }

    [Theory]
    [InlineData(48000, 3)]
    [InlineData(40000, 2)]
    [InlineData(40001, 3)]
    [InlineData(16000, 0)]
    [InlineData(20000, 0)]
    [InlineData(24000, 1)]
    public void SampleRateIndex_is_torch_bucketize_with_right_false(int rate, int bucket)
    {
        //Arrange
        string json = VoxCpm2TestModel.TinyConfigJson(audioVae: VoxCpm2TestModel.TinyAudioVaeJson()
            .Replace("\"out_sample_rate\": 48000", "\"out_sample_rate\": " + rate, StringComparison.Ordinal));

        //Act
        int index = VoxCpm2Config.Parse(json, "tiny").AudioVae.SampleRateIndex;

        //Assert
        index.Should().Be(bucket);
    }

    [Fact]
    public void Parse_gives_the_publishers_defaults_to_the_fields_a_file_leaves_out()
    {
        //Arrange - every optional field the publisher's pydantic models default, taken out of the published file.
        JsonObject root = JsonNode.Parse(VoxCpm2TestModel.PublishedConfigJson).AsObject();
        foreach (string name in new[]
        {
            "patch_size", "feat_dim", "scalar_quantization_latent_dim", "scalar_quantization_scale",
            "residual_lm_num_layers", "residual_lm_no_rope", "max_length", "audio_vae_config"
        })
        {
            root.Remove(name);
        }

        root["encoder_config"].AsObject().Remove("num_layers");
        root["dit_config"].AsObject().Remove("num_layers");

        //Act
        VoxCpm2Config config = VoxCpm2Config.Parse(root.ToJsonString(), "config.json");

        //Assert - the same values, except the two layer counts (default 4) and the residual model's rotary
        //embedding, which residual_lm_no_rope defaults to keeping.
        config.PatchSize.Should().Be(4);
        config.FeatureDim.Should().Be(64);
        config.FsqLatentDim.Should().Be(512);
        config.FsqScale.Should().Be(9);
        config.MaxLength.Should().Be(8192);
        config.ResidualLm.Layers.Should().Be(8);
        config.ResidualLm.Rope.Should().BeTrue();
        config.LocalEncoder.Layers.Should().Be(4);
        config.LocalDit.Layers.Should().Be(4);
        config.AudioVae.DecoderRates.Should().Equal(8, 6, 5, 2, 2, 2);
        config.AudioVae.SrBinBoundaries.Should().Equal(20000, 30000, 40000);
        config.AudioVae.OutSampleRate.Should().Be(48000);
    }

    [Fact]
    public void Parse_reads_the_tiny_configuration()
    {
        //Act
        VoxCpm2Config config = VoxCpm2Config.Parse(VoxCpm2TestModel.TinyConfigJson(), "tiny");

        //Assert
        Describe(config.BaseLm).Should().Be("base_lm 64/80 x2 4q/2kv x16 rope causal");
        Describe(config.ResidualLm).Should().Be("residual_lm 64/80 x2 4q/2kv x16 norope causal");
        Describe(config.LocalEncoder).Should().Be("feat_encoder.encoder 32/48 x2 4q/2kv x16 rope bidirectional");
        config.PatchSize.Should().Be(2);
        config.LocalDitPositions.Should().Be(7);
        config.AudioVae.DecodeChunkSize.Should().Be(6);
    }

    [Theory]
    [InlineData("\"architecture\": \"voxcpm2\"", "\"architecture\": \"voxcpm\"", "architecture")]
    [InlineData("\"architecture\": \"voxcpm2\",", "", "architecture")]
    [InlineData("\"use_mup\": false", "\"use_mup\": true", "use_mup")]
    [InlineData("\"type\": \"longrope\"", "\"type\": \"dynamic\"", "longrope")]
    [InlineData("\"mean_mode\": false", "\"dit_mean_mode\": true", "dit_mean_mode")]
    [InlineData("\"feat_dim\": 8", "\"feat_dim\": 16", "feat_dim")]
    public void Parse_refuses_what_the_graphs_would_compute_wrongly(string find, string replace, string named)
    {
        //Arrange
        string json = VoxCpm2TestModel.TinyConfigJson().Replace(find, replace, StringComparison.Ordinal);

        //Act
        Action act = () => VoxCpm2Config.Parse(json, "tiny");

        //Assert
        act.Should().Throw<Exception>().Which.Message.Should().Contain(named);
    }

    [Fact]
    public void Parse_refuses_a_use_mup_left_at_its_default_of_true()
    {
        //Arrange
        string json = VoxCpm2TestModel.TinyConfigJson().Replace("\"use_mup\": false, ", string.Empty,
            StringComparison.Ordinal);

        //Act
        Action act = () => VoxCpm2Config.Parse(json, "tiny");

        //Assert
        act.Should().Throw<NotSupportedException>().Which.Message.Should().Contain("use_mup");
    }

    [Theory]
    [InlineData(", \"use_noise_block\": true", "use_noise_block")]
    [InlineData(", \"cond_out_layer\": true", "cond_out_layer")]
    [InlineData(", \"cond_type\": \"concat\"", "concat")]
    public void Parse_refuses_an_audio_vae_it_does_not_build(string extra, string named)
    {
        //Arrange
        string json = VoxCpm2TestModel.TinyConfigJson(audioVae: VoxCpm2TestModel.TinyAudioVaeJson(extra: extra));

        //Act
        Action act = () => VoxCpm2Config.Parse(json, "tiny");

        //Assert
        act.Should().Throw<NotSupportedException>().Which.Message.Should().Contain(named);
    }

    [Fact]
    public void Parse_refuses_factor_lists_that_do_not_fit_the_head()
    {
        //Arrange - a head of 32 needs 16 factors; the tiny file lists 8.
        string json = VoxCpm2TestModel.TinyConfigJson().Replace("\"kv_channels\": 16, \"rope_scaling\"",
            "\"kv_channels\": 32, \"rope_scaling\"", StringComparison.Ordinal);

        //Act
        Action act = () => VoxCpm2Config.Parse(json, "tiny");

        //Assert
        act.Should().Throw<CheckpointFormatException>().Which.Message.Should().Contain("rotary scaling factors");
    }

    [Fact]
    public void Parse_refuses_text_that_is_not_json()
    {
        //Act
        Action act = () => VoxCpm2Config.Parse("{not json", "tiny");

        //Assert
        act.Should().Throw<CheckpointFormatException>();
    }

    private static string Describe(VoxCpm2StackConfig stack)
        => stack.Module + " " + stack.HiddenSize + "/" + stack.IntermediateSize + " x" + stack.Layers + " " +
           stack.Heads + "q/" + stack.KeyValueHeads + "kv x" + stack.HeadDim + " " + (stack.Rope ? "rope" : "norope") +
           " " + (stack.Causal ? "causal" : "bidirectional");

    private static int Count(string text, string part) => text.Split(part).Length - 1;

    [Fact]
    public void The_published_configuration_is_the_one_the_spec_lists()
        => Count(VoxCpm2TestModel.PublishedConfigJson, "\"num_hidden_layers\": 28").Should().Be(1);

    [Fact]
    public void The_tiny_configuration_lists_eight_factors_for_a_head_of_sixteen()
        => VoxCpm2Config.Parse(VoxCpm2TestModel.TinyConfigJson(), "tiny").Rope.ShortFactor.Select(value => value)
            .Should().Equal(1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5);
}
