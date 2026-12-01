using System;
using SilverAssertions;
using Xunit;

namespace CodeBrix.Ollama.ModelManager.Tests;

/// <summary>
/// Covers the single-precision exponential the Qwen3-TTS conversion folds the snake parameters with: it is
/// PyTorch's (SLEEF's 1.0-ULP <c>expf</c> with fused multiply-adds), not the correctly rounded one, and the two
/// differ in the last bit for some inputs.
/// </summary>
/// <remarks>
/// The expected bits were computed with an exact-arithmetic transcription of SLEEF's algorithm, the same one whose
/// output matched every one of the 23,040 folded snake parameters of the engine converter's own conversion of
/// the published Qwen3-TTS Base checkpoint. The first four inputs are ones where a correctly rounded exponential
/// gives one bit more.
/// </remarks>
public sealed class TorchSingleExpTests
{
    [Theory]
    [InlineData(0xc03ffecdu, 0x3d4bf158u)]
    [InlineData(0xc03ff8d0u, 0x3d4c046eu)]
    [InlineData(0xc03fee09u, 0x3d4c26ccu)]
    [InlineData(0xc03fc8e8u, 0x3d4c9d5eu)]
    [InlineData(0x00000000u, 0x3f800000u)]
    [InlineData(0x3f800000u, 0x402df854u)]
    [InlineData(0xbf800000u, 0x3ebc5ab2u)]
    [InlineData(0x41200000u, 0x46ac14eeu)]
    [InlineData(0xc1f00000u, 0x29d2b706u)]
    [InlineData(0x42b00000u, 0x7ef882b7u)]
    [InlineData(0xc2c80000u, 0x0000001bu)]
    public void Exp_reproduces_the_tensor_librarys_bits(uint input, uint expected)
    {
        //Arrange
        float value = BitConverter.UInt32BitsToSingle(input);

        //Act
        float result = TorchSingleExp.Exp(value);

        //Assert
        BitConverter.SingleToUInt32Bits(result).Should().Be(expected);
    }

    [Fact]
    public void Exp_flushes_below_minus_104_saturates_above_100_and_keeps_not_a_number()
    {
        //Act and assert
        TorchSingleExp.Exp(-104.5f).Should().Be(0f);
        TorchSingleExp.Exp(100.5f).Should().Be(float.PositiveInfinity);
        TorchSingleExp.Exp(95f).Should().Be(float.PositiveInfinity);
        float.IsNaN(TorchSingleExp.Exp(float.NaN)).Should().BeTrue();
    }

    [Fact]
    public void Exp_stays_within_one_unit_in_the_last_place_of_the_correctly_rounded_value()
    {
        //Arrange
        int worst = 0;

        //Act
        for (float x = -80f; x < 80f; x += 0.01171875f)
        {
            int exact = BitConverter.SingleToInt32Bits((float)Math.Exp(x));
            int ours = BitConverter.SingleToInt32Bits(TorchSingleExp.Exp(x));
            worst = Math.Max(worst, Math.Abs(exact - ours));
        }

        //Assert
        worst.Should().BeLessThanOrEqualTo(1);
    }
}
