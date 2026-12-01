using System.Linq;
using SilverAssertions;
using Xunit;

namespace CodeBrix.Ollama.ModelManager.Tests;

/// <summary>
/// Holds the SNAC layout to the publisher's own module tree - the names its state dictionary uses and the shapes
/// its constructors give each parameter - for the 24 kHz model, spot-checked by hand, and to the length
/// arithmetic the exported graph relies on.
/// </summary>
public sealed class SnacDecoderLayoutTests
{
    [Fact]
    public void Layout_of_the_24kHz_model_lays_out_the_quantizers_as_the_publisher_names_them()
    {
        //Act
        SnacDecoderLayout layout = SnacTestModel.Snac24kHz();

        //Assert
        layout.Quantizers.Select(quantizer => quantizer.Stride).Should().Equal(4, 2, 1);
        layout.Quantizers.Select(quantizer => quantizer.LengthPerCoarsest).Should().Equal(1, 2, 4);
        layout.Quantizers.Select(quantizer => quantizer.CodesInputName).Should().Equal("codes_0", "codes_1", "codes_2");
        layout.Quantizers[0].CodebookName.Should().Be("quantizer.quantizers.0.codebook.weight");
        layout.Quantizers[0].CodebookShape.Should().Equal(4096L, 8L);
        layout.Quantizers[2].OutProjection.Module.Should().Be("quantizer.quantizers.2.out_proj");
        layout.Quantizers[2].OutProjection.WeightShape.Should().Equal(768L, 8L, 1L);
        layout.Quantizers[2].InProjection.WeightShape.Should().Equal(8L, 768L, 1L);
        layout.LatentPerCoarsest.Should().Be(4);
    }

    [Fact]
    public void Layout_of_the_24kHz_model_lays_out_the_decoder_as_the_publisher_names_it()
    {
        //Act
        SnacDecoderLayout layout = SnacTestModel.Snac24kHz();

        //Assert
        layout.InputDepthwiseConv.Module.Should().Be("decoder.model.0");
        layout.InputDepthwiseConv.WeightShape.Should().Equal(768L, 1L, 7L);
        layout.InputDepthwiseConv.Groups.Should().Be(768);
        layout.InputDepthwiseConv.Padding.Should().Be(3);
        layout.InputConv.Module.Should().Be("decoder.model.1");
        layout.InputConv.WeightShape.Should().Equal(1024L, 768L, 1L);

        layout.Blocks.Select(block => block.Module).Should().Equal(
            "decoder.model.2", "decoder.model.3", "decoder.model.4", "decoder.model.5");
        SnacDecoderBlockLayout first = layout.Blocks[0];
        first.Snake.AlphaName.Should().Be("decoder.model.2.block.0.alpha");
        first.Snake.AlphaShape.Should().Equal(1L, 1024L, 1L);
        first.Upsample.Module.Should().Be("decoder.model.2.block.1");
        first.Upsample.IsTransposed.Should().BeTrue();
        first.Upsample.WeightShape.Should().Equal(1024L, 512L, 16L);
        first.Upsample.MagnitudeShape.Should().Equal(1024L, 1L, 1L);
        first.Upsample.Stride.Should().Be(8);
        first.Upsample.Padding.Should().Be(4);
        first.Upsample.OutputPadding.Should().Be(0);
        first.NoiseProjection.Module.Should().Be("decoder.model.2.block.2.linear");
        first.NoiseProjection.WeightShape.Should().Equal(512L, 512L, 1L);
        first.NoiseProjection.HasBias.Should().BeFalse();
        first.ResidualUnits.Select(unit => unit.Module).Should().Equal(
            "decoder.model.2.block.3", "decoder.model.2.block.4", "decoder.model.2.block.5");
        first.ResidualUnits.Select(unit => unit.DilatedConv.Padding).Should().Equal(3, 9, 27);
        first.ResidualUnits[2].DilatedConv.Module.Should().Be("decoder.model.2.block.5.block.1");
        first.ResidualUnits[2].DilatedConv.WeightShape.Should().Equal(512L, 1L, 7L);
        first.ResidualUnits[2].DilatedConv.Groups.Should().Be(512);
        first.ResidualUnits[2].DilatedConv.Dilation.Should().Be(9);
        first.ResidualUnits[2].PointwiseConv.Module.Should().Be("decoder.model.2.block.5.block.3");
        first.ResidualUnits[2].SecondSnake.AlphaName.Should().Be("decoder.model.2.block.5.block.2.alpha");

        layout.Blocks[3].Upsample.WeightShape.Should().Equal(128L, 64L, 4L);
        layout.Blocks[3].Upsample.Padding.Should().Be(1);
        layout.FinalSnake.AlphaName.Should().Be("decoder.model.6.alpha");
        layout.FinalSnake.AlphaShape.Should().Equal(1L, 64L, 1L);
        layout.FinalConv.Module.Should().Be("decoder.model.7");
        layout.FinalConv.WeightShape.Should().Equal(1L, 64L, 7L);
        layout.TanhModule.Should().Be("decoder.model.8");
    }

    [Fact]
    public void Layout_of_the_24kHz_model_gives_every_noise_input_the_length_after_its_transposed_convolution()
    {
        //Act
        SnacDecoderLayout layout = SnacTestModel.Snac24kHz();

        //Assert - with N the latent length, the lengths are 8N, 64N, 256N and 512N, and the audio is 512N.
        layout.Blocks.Select(block => block.LengthPerLatent).Should().Equal(8L, 64L, 256L, 512L);
        layout.Blocks.Select(block => block.NoiseInputName).Should().Equal("noise_0", "noise_1", "noise_2", "noise_3");
        layout.AudioPerLatent.Should().Be(512);
        long length = 10;
        foreach (SnacDecoderBlockLayout block in layout.Blocks)
        {
            length = block.Upsample.OutputLength(length);
            length.Should().Be(10 * block.LengthPerLatent);
        }
    }

    [Fact]
    public void Layout_of_the_24kHz_model_lays_out_the_encoder_it_leaves_behind()
    {
        //Act
        SnacDecoderLayout layout = SnacTestModel.Snac24kHz();

        //Assert
        layout.EncoderConvs[0].Module.Should().Be("encoder.block.0");
        layout.EncoderConvs[0].WeightShape.Should().Equal(48L, 1L, 7L);
        SnacConvLayout downsample = layout.EncoderConvs.Single(conv => conv.Module == "encoder.block.1.block.4");
        downsample.WeightShape.Should().Equal(96L, 48L, 4L);
        downsample.Stride.Should().Be(2);
        layout.EncoderConvs.Single(conv => conv.Module == "encoder.block.4.block.0.block.1")
            .WeightShape.Should().Equal(384L, 1L, 7L);
        layout.EncoderConvs[^1].Module.Should().Be("encoder.block.5");
        layout.EncoderConvs[^1].WeightShape.Should().Equal(768L, 1L, 7L);
        layout.EncoderSnakes.Should().Contain(snake => snake.AlphaName == "encoder.block.4.block.3.alpha");
    }

    [Fact]
    public void Layout_of_the_24kHz_model_counts_what_decoding_reads_and_what_it_leaves_behind()
    {
        //Act
        SnacDecoderLayout layout = SnacTestModel.Snac24kHz();

        //Assert - three out_proj, two input convolutions, eight per block (one transposed, one noise projection,
        //six in the residual units) and the last one; an activation per block, two per residual unit and the
        //last one; and the encoder's first, last and seven per block, plus three in_proj.
        layout.DecodeConvs.Should().HaveCount(3 + 2 + (4 * 8) + 1);
        layout.DecodeSnakes.Should().HaveCount((4 * 7) + 1);
        layout.EncoderConvs.Should().HaveCount(1 + (4 * 7) + 1);
        layout.EncoderSnakes.Should().HaveCount(4 * 7);
        layout.SkippedConvs.Should().HaveCount(30 + 3);
    }

    [Fact]
    public void Layout_of_an_odd_stride_pads_the_transposed_convolution_the_way_the_publisher_does()
    {
        //Arrange
        string json = SnacTestModel.TinyConfigJson
            .Replace("\"decoder_rates\": [2, 2]", "\"decoder_rates\": [3, 2]", System.StringComparison.Ordinal)
            .Replace("\"encoder_rates\": [2, 2]", "\"encoder_rates\": [3, 2]", System.StringComparison.Ordinal);

        //Act
        var layout = new SnacDecoderLayout(SnacDecoderConfig.Parse(json, "config.json"));

        //Assert - kernel 2s, padding ceil(s/2), output padding s % 2, and still exactly s times longer.
        SnacConvLayout upsample = layout.Blocks[0].Upsample;
        upsample.Kernel.Should().Be(6);
        upsample.Padding.Should().Be(2);
        upsample.OutputPadding.Should().Be(1);
        upsample.OutputLength(5).Should().Be(15);
        layout.AudioPerLatent.Should().Be(6);
    }

    [Fact]
    public void Layout_of_a_model_with_neither_depthwise_layers_nor_noise_shifts_every_module_down()
    {
        //Arrange
        string json = SnacTestModel.TinyConfigJson
            .Replace("\"noise\": true", "\"noise\": false", System.StringComparison.Ordinal)
            .Replace("\"depthwise\": true", "\"depthwise\": false", System.StringComparison.Ordinal);

        //Act
        var layout = new SnacDecoderLayout(SnacDecoderConfig.Parse(json, "config.json"));

        //Assert
        layout.InputDepthwiseConv.Should().BeNull();
        layout.InputConv.Module.Should().Be("decoder.model.0");
        layout.InputConv.WeightShape.Should().Equal(8L, 8L, 7L);
        layout.Blocks[0].Module.Should().Be("decoder.model.1");
        layout.Blocks[0].NoiseProjection.Should().BeNull();
        layout.Blocks[0].ResidualUnits[0].Module.Should().Be("decoder.model.1.block.2");
        layout.Blocks[0].ResidualUnits[0].DilatedConv.WeightShape.Should().Equal(4L, 4L, 7L);
        layout.FinalConv.Module.Should().Be("decoder.model.4");
        layout.EncoderConvs[^1].Groups.Should().Be(1);
    }

    [Fact]
    public void Reciprocal_is_one_over_alpha_plus_the_epsilon_in_single_precision()
    {
        //Act
        float[] reciprocal = SnacSnakeLayout.Reciprocal(new[] { 1f, 0.5f, 0f });

        //Assert - 1 + 1e-9 rounds to 1 in single precision; nought keeps the epsilon alone.
        reciprocal.Should().Equal(1f, 2f, 1f / 1e-9f);
    }

    [Theory]
    [InlineData(1L, "T0")]
    [InlineData(4L, "4*T0")]
    [InlineData(2048L, "2048*T0")]
    public void LengthName_spells_a_multiple_of_the_coarsest_length(long multiple, string expected)
        => SnacDecoderLayout.LengthName(multiple).Should().Be(expected);
}
