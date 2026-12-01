using System;
using System.Linq;
using SilverAssertions;
using Xunit;

namespace CodeBrix.Ollama.ModelManager.Tests;

/// <summary>
/// Holds <see cref="VoxCpm2BlockQuantizer"/> to the <c>MatMulNBits</c> layout at eight bits, against values worked
/// out by hand: blocks of 32 down each row, one scale per block equal to its largest magnitude over 127, bytes
/// <c>round_half_even(w / scale) + 128</c>, a padded last block, an all-nought block, and rows placed at an offset
/// so that the query, key and value weights pack into one tensor.
/// </summary>
public sealed class VoxCpm2BlockQuantizerTests
{
    [Fact]
    public void Quantize_packs_two_rows_of_forty_into_two_blocks_each_as_worked_out_by_hand()
    {
        //Arrange - row 0: block 0 has a largest magnitude of 127 (scale 1), block 1 of 7.9375 (scale 1/16); row 1
        //is all nought. Every value below is an exact float and every quotient is exact, so the halves are halves.
        var weight = new float[2 * 40];
        float[] first = { 127f, -127f, 63.5f, 0.5f, 1.5f, -2.5f, 0f, 10f };
        Array.Copy(first, 0, weight, 0, first.Length);
        float[] second = { 7.9375f, -3.96875f, 0.03125f, 0.09375f, -0.0625f };
        Array.Copy(second, 0, weight, 32, second.Length);
        var packed = new byte[2 * 2 * 32];
        var scales = new float[2 * 2];

        //Act
        VoxCpm2BlockQuantizer.Quantize(weight, 2, 40, packed, 0, scales, 0);

        //Assert
        scales.Should().Equal(1f, 0.0625f, 0f, 0f);
        packed.Take(8).Should().Equal(new byte[] { 255, 1, 192, 128, 130, 126, 128, 138 });
        packed.Skip(8).Take(24).Should().OnlyContain(value => value == 128);
        packed.Skip(32).Take(5).Should().Equal(new byte[] { 255, 64, 128, 130, 127 });
        packed.Skip(37).Take(27).Should().OnlyContain(value => value == 128, "the eight values past K are padding");
        packed.Skip(64).Should().OnlyContain(value => value == 128, "an all-nought block stores the zero point");
    }

    [Fact]
    public void Quantize_never_writes_the_byte_nought_and_the_largest_value_comes_back_exactly()
    {
        //Arrange
        var weight = new float[64];
        for (int i = 0; i < weight.Length; i++)
        {
            weight[i] = (float)Math.Sin(i * 0.37) * (i % 2 == 0 ? 3f : -3f);
        }

        var packed = new byte[64];
        var scales = new float[2];

        //Act
        VoxCpm2BlockQuantizer.Quantize(weight, 1, 64, packed, 0, scales, 0);

        //Assert
        packed.Should().NotContain((byte)0);
        for (int block = 0; block < 2; block++)
        {
            float largest = weight.Skip(block * 32).Take(32).Max(Math.Abs);
            scales[block].Should().Be(largest / 127f);
            for (int i = 0; i < 32; i++)
            {
                float back = VoxCpm2BlockQuantizer.Dequantize(packed[(block * 32) + i], scales[block]);
                Math.Abs(back - weight[(block * 32) + i]).Should().BeLessThanOrEqualTo(scales[block] / 2 * 1.0001f);
            }
        }
    }

    [Fact]
    public void Quantize_places_rows_at_an_offset_so_that_several_weights_pack_into_one_tensor()
    {
        //Arrange - a [1, 32] "query" and a [2, 32] "key", each quantized alone, then into one [3, 1, 32] buffer.
        float[] query = Enumerable.Range(0, 32).Select(i => (float)i).ToArray();
        float[] key = Enumerable.Range(0, 64).Select(i => -(float)i / 8).ToArray();
        var queryAlone = new byte[32];
        var keyAlone = new byte[64];
        var queryScale = new float[1];
        var keyScales = new float[2];
        var packed = new byte[96];
        var scales = new float[3];

        //Act
        VoxCpm2BlockQuantizer.Quantize(query, 1, 32, queryAlone, 0, queryScale, 0);
        VoxCpm2BlockQuantizer.Quantize(key, 2, 32, keyAlone, 0, keyScales, 0);
        VoxCpm2BlockQuantizer.Quantize(query, 1, 32, packed, 0, scales, 0);
        VoxCpm2BlockQuantizer.Quantize(key, 2, 32, packed, 32, scales, 1);

        //Assert
        packed.Take(32).Should().Equal(queryAlone);
        packed.Skip(32).Should().Equal(keyAlone);
        scales.Should().Equal(queryScale[0], keyScales[0], keyScales[1]);
    }

    [Fact]
    public void BlockCount_rounds_a_partial_block_up()
    {
        //Assert
        VoxCpm2BlockQuantizer.BlockCount(32).Should().Be(1);
        VoxCpm2BlockQuantizer.BlockCount(33).Should().Be(2);
        VoxCpm2BlockQuantizer.BlockCount(80).Should().Be(3);
        VoxCpm2BlockQuantizer.BlockCount(2048).Should().Be(64);
        VoxCpm2BlockQuantizer.BlockCount(6144).Should().Be(192);
    }

    [Fact]
    public void Quantize_refuses_a_weight_that_is_not_the_shape_it_is_said_to_be()
    {
        //Act
        Action act = () => VoxCpm2BlockQuantizer.Quantize(new float[10], 2, 4, new byte[64], 0, new float[2], 0);

        //Assert
        act.Should().Throw<ArgumentException>();
    }
}
