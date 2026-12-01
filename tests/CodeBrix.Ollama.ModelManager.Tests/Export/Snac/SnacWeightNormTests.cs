using System;
using SilverAssertions;
using Xunit;

namespace CodeBrix.Ollama.ModelManager.Tests;

/// <summary>
/// Holds weight-norm folding to values worked out by hand: <c>w = g * v / ||v||</c>, one norm per entry of
/// dimension nought - per OUTPUT channel of a convolution's <c>[out, in, k]</c> weight and per INPUT channel of
/// a transposed convolution's <c>[in, out, k]</c> weight, which is what the framework's default <c>dim=0</c>
/// means for each.
/// </summary>
public sealed class SnacWeightNormTests
{
    [Fact]
    public void Fold_scales_each_output_channel_of_a_convolution_by_its_magnitude_over_its_norm()
    {
        //Arrange - two output channels: ||(3, 4)|| = 5 and ||(0, 5)|| = 5
        float[] direction = { 3f, 4f, 0f, 5f };
        float[] magnitude = { 10f, 2f };

        //Act
        float[] weight = SnacWeightNorm.Fold("conv", magnitude, direction, new long[] { 2, 1, 2 });

        //Assert
        weight.Should().Equal(6f, 8f, 0f, 2f);
    }

    [Fact]
    public void Fold_normalizes_a_transposed_convolution_per_input_channel()
    {
        //Arrange - a [in = 2, out = 2, k = 1] weight. Per input channel the norms are ||(3, 4)|| = 5 and
        //||(6, 8)|| = 10; normalizing per OUTPUT channel instead would divide by ||(3, 6)|| and ||(4, 8)||.
        float[] direction = { 3f, 4f, 6f, 8f };
        float[] magnitude = { 10f, 5f };

        //Act
        float[] weight = SnacWeightNorm.Fold("upsample", magnitude, direction, new long[] { 2, 2, 1 });

        //Assert
        weight.Should().Equal(6f, 8f, 3f, 4f);
    }

    [Fact]
    public void Fold_multiplies_by_one_single_precision_scale_per_row()
    {
        //Arrange - ||(1, 2, 2)|| = 3, so the scale is 1/3 rounded to single precision, and each value is that
        //scale times the direction, rounded once more.
        float[] direction = { 1f, 2f, 2f };
        float[] magnitude = { 1f };
        float scale = 1f / 3f;

        //Act
        float[] weight = SnacWeightNorm.Fold("conv", magnitude, direction, new long[] { 1, 1, 3 });

        //Assert
        weight.Should().Equal(1f * scale, 2f * scale, 2f * scale);
    }

    [Fact]
    public void Fold_takes_the_norm_over_every_dimension_but_the_first()
    {
        //Arrange - one output channel of [1, 2, 2]: ||(1, 1, 1, 1)|| = 2 over both trailing dimensions.
        float[] direction = { 1f, 1f, 1f, 1f };
        float[] magnitude = { 4f };

        //Act
        float[] weight = SnacWeightNorm.Fold("conv", magnitude, direction, new long[] { 1, 2, 2 });

        //Assert
        weight.Should().Equal(2f, 2f, 2f, 2f);
    }

    [Fact]
    public void Fold_refuses_a_row_with_no_direction()
    {
        //Arrange
        float[] direction = { 1f, 0f, 0f, 0f };

        //Act
        Action act = () => SnacWeightNorm.Fold("decoder.model.1", new[] { 1f, 1f }, direction, new long[] { 2, 1, 2 });

        //Assert
        act.Should().Throw<CheckpointFormatException>().Which.Message.Should().Contain("Row 1")
            .And.Contain("decoder.model.1");
    }

    [Fact]
    public void Fold_refuses_a_magnitude_that_does_not_fit_the_direction()
    {
        //Act
        Action act = () => SnacWeightNorm.Fold("conv", new[] { 1f }, new[] { 1f, 2f }, new long[] { 2, 1, 1 });

        //Assert
        act.Should().Throw<ArgumentException>();
    }
}
