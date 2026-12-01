using System;
using System.Buffers.Binary;
using System.IO;
using System.Linq;
using System.Text;
using System.Threading.Tasks;
using SilverAssertions;
using Xunit;

namespace CodeBrix.Ollama.ModelManager.Tests;

/// <summary>
/// Covers Llama 3 rotary scaling: the per-frequency factors against values worked out by hand from the formula,
/// where the configuration's parameters are read from and what they default to, which scalings are still
/// refused, and the <c>rope_freqs.weight</c> tensor a conversion writes for it.
/// </summary>
/// <remarks>
/// <para>
/// THE HAND-WORKED VALUES. For frequency i of a head d wide, the wavelength is 2 pi base^(2i/d). It is below
/// original/high_freq_factor - a high frequency - the factor is 1; above original/low_freq_factor - a low one -
/// it is the scaling factor; in between, smooth = (original / wavelength - low) / (high - low) and the factor is
/// 1 / ((1 - smooth) / factor + smooth). The values below were worked out from that with bc at 30 digits.
/// </para>
/// <para>
/// A head 16 wide with base 10000 has the wavelengths 2 pi 10^(i/2): 6.28, 19.87, 62.83, 198.7, 628.3, 1986.9,
/// 6283.2 and 19869.2. With an original context of 8192 and frequency factors 1 and 4 the bounds are 2048 and
/// 8192, so the first six are 1, the last is the factor, and the seventh is in the band: smooth = (8192 /
/// 6283.1853 - 1) / 3 = 0.1012658, giving 7.7308902 with a factor of 32 and 4.6814826 with a factor of 8.
/// </para>
/// <para>
/// Maya1's own head is 128 wide with base 500000. Its wavelength 2 pi 500000^(i/64) passes 2048 between i = 28
/// (1956.5) and i = 29 (2401.7) and passes 8192 between i = 34 (6695.1) and i = 35 (8218.7), so 29 factors are
/// 1, 29 are 32, and the six from i = 29 to 34 are 1.2349370, 1.6513292, 2.2766595, 3.2922621, 5.1715956 and
/// 9.6667290.
/// </para>
/// </remarks>
public sealed class Llama3RopeScalingTests
{
    private const double Tolerance = 1e-5;

    [Fact]
    public void ComputeFactors_puts_one_frequency_in_each_band_where_the_formula_puts_it()
    {
        //Arrange
        var scaling = new Llama3RopeScaling(32.0, 1.0, 4.0, 8192.0, 10000.0, 16);

        //Act
        float[] factors = scaling.ComputeFactors();

        //Assert
        factors.Should().HaveCount(8);
        factors.Take(6).Should().OnlyContain(factor => factor == 1f);
        ((double)factors[6]).Should().BeApproximately(7.7308902188, Tolerance);
        factors[7].Should().Be(32f);
    }

    [Fact]
    public void ComputeFactors_blends_by_the_scaling_factor_it_is_given()
    {
        //Arrange
        var scaling = new Llama3RopeScaling(8.0, 1.0, 4.0, 8192.0, 10000.0, 16);

        //Act
        float[] factors = scaling.ComputeFactors();

        //Assert
        ((double)factors[6]).Should().BeApproximately(4.6814825972, Tolerance);
        factors[7].Should().Be(8f);
    }

    [Fact]
    public void ComputeFactors_for_a_head_shaped_like_maya1s_matches_the_hand_worked_values()
    {
        //Arrange
        var scaling = new Llama3RopeScaling(32.0, 1.0, 4.0, 8192.0, 500000.0, 128);
        double[] band = { 1.2349370338, 1.6513292458, 2.2766595360, 3.2922621029, 5.1715955831, 9.6667289788 };

        //Act
        float[] factors = scaling.ComputeFactors();

        //Assert
        factors.Should().HaveCount(64);
        factors.Take(29).Should().OnlyContain(factor => factor == 1f);
        factors.Skip(35).Should().OnlyContain(factor => factor == 32f);
        for (int i = 0; i < band.Length; i++)
        {
            ((double)factors[29 + i]).Should().BeApproximately(band[i], band[i] * Tolerance);
        }
    }

    /// <summary>
    /// The factors of Llama 3.1 8B - a head 128 wide, base 500000, factor 8, frequency factors 1 and 4, original
    /// context 8192 - bit for bit as the engine's own converter wrote them: these are the 64 floats of the
    /// <c>rope_freqs.weight</c> tensor in the inference engine project's own conversion of that model
    /// (ggml-org/Meta-Llama-3.1-8B-Instruct-Q4_0-GGUF, meta-llama-3.1-8b-instruct-q4_0.gguf, the last 256
    /// bytes of the file), read on 2026-11-30. They are a reference for the single-precision steps and nothing
    /// is converted from them.
    /// </summary>
    [Fact]
    public void ComputeFactors_matches_the_engine_converters_own_output_bit_for_bit()
    {
        //Arrange
        var scaling = new Llama3RopeScaling(8.0, 1.0, 4.0, 8192.0, 500000.0, 128);
        uint[] band = { 0x3f9a8ed5, 0x3fc6d64a, 0x4001af1d, 0x402c732e, 0x406bcace, 0x40a83c06 };

        //Act
        float[] factors = scaling.ComputeFactors();

        //Assert
        factors.Take(29).Should().OnlyContain(factor => factor == 1f);
        for (int i = 0; i < band.Length; i++)
        {
            ((uint)BitConverter.SingleToInt32Bits(factors[29 + i])).Should().Be(band[i]);
        }

        factors.Skip(35).Should().OnlyContain(factor => factor == 8f);
    }

    [Fact]
    public void ComputeFactors_gives_a_head_of_odd_width_a_factor_for_its_last_dimension_too()
        => new Llama3RopeScaling(8.0, 1.0, 4.0, 8192.0, 10000.0, 7).ComputeFactors().Should().HaveCount(4);

    [Fact]
    public void ComputeFactorBytes_writes_each_factor_as_a_little_endian_float()
    {
        //Arrange
        var scaling = new Llama3RopeScaling(32.0, 1.0, 4.0, 8192.0, 10000.0, 16);
        float[] factors = scaling.ComputeFactors();

        //Act
        byte[] bytes = scaling.ComputeFactorBytes();

        //Assert
        bytes.Should().HaveCount(factors.Length * 4);
        for (int i = 0; i < factors.Length; i++)
        {
            BinaryPrimitives.ReadSingleLittleEndian(bytes.AsSpan(i * 4)).Should().Be(factors[i]);
        }
    }

    [Fact]
    public void The_constructor_refuses_a_head_with_no_width()
    {
        //Act
        Action act = () => _ = new Llama3RopeScaling(8.0, 1.0, 4.0, 8192.0, 10000.0, 0);

        //Assert
        act.Should().Throw<CheckpointFormatException>();
    }

    [Fact]
    public void LlamaArchitecture_reads_every_parameter_the_configuration_gives()
    {
        //Act
        LlamaArchitecture architecture = Load("\"rope_scaling\": {\"rope_type\": \"llama3\", \"factor\": 32.0, " +
            "\"low_freq_factor\": 2.0, \"high_freq_factor\": 8.0, \"original_max_position_embeddings\": 4096}, " +
            "\"rope_theta\": 500000.0");

        //Assert
        Llama3RopeScaling scaling = architecture.RopeScaling;
        scaling.Should().NotBeNull();
        scaling.Factor.Should().Be(32.0);
        scaling.LowFrequencyFactor.Should().Be(2.0);
        scaling.HighFrequencyFactor.Should().Be(8.0);
        scaling.OriginalContextLength.Should().Be(4096.0);
        scaling.RopeTheta.Should().Be(500000.0);
        scaling.Dimension.Should().Be(16L);
    }

    [Fact]
    public void LlamaArchitecture_fills_in_what_the_parameters_leave_out_the_way_the_engine_does()
    {
        //Act
        LlamaArchitecture architecture = Load("\"rope_scaling\": {\"type\": \"llama3\"}");

        //Assert
        Llama3RopeScaling scaling = architecture.RopeScaling;
        scaling.Factor.Should().Be(8.0);
        scaling.LowFrequencyFactor.Should().Be(1.0);
        scaling.HighFrequencyFactor.Should().Be(4.0);
        scaling.OriginalContextLength.Should().Be(8192.0);
        scaling.RopeTheta.Should().Be(10000.0);
    }

    [Fact]
    public void LlamaArchitecture_takes_the_model_level_original_context_when_the_parameters_have_none()
    {
        //Act
        LlamaArchitecture architecture = Load("\"rope_scaling\": {\"rope_type\": \"llama3\"}, " +
            "\"original_max_position_embeddings\": 2048");

        //Assert
        architecture.RopeScaling.OriginalContextLength.Should().Be(2048.0);
    }

    [Fact]
    public void LlamaArchitecture_reads_rope_parameters_in_place_of_rope_scaling()
    {
        //Act
        LlamaArchitecture architecture = Load("\"rope_parameters\": {\"rope_type\": \"llama3\", \"factor\": 16.0, " +
            "\"rope_theta\": 250000.0}");

        //Assert
        architecture.RopeScaling.Factor.Should().Be(16.0);
        architecture.RopeScaling.RopeTheta.Should().Be(250000.0);
    }

    [Fact]
    public void LlamaArchitecture_reads_the_rope_type_whatever_its_case()
        => Load("\"rope_scaling\": {\"rope_type\": \"Llama3\"}").RopeScaling.Should().NotBeNull();

    [Fact]
    public void LlamaArchitecture_with_no_rope_scaling_has_none()
        => Load("\"rope_scaling\": null").RopeScaling.Should().BeNull();

    [Theory]
    [InlineData("\"rope_scaling\": {\"rope_type\": \"yarn\", \"factor\": 4.0}", "yarn")]
    [InlineData("\"rope_scaling\": {\"type\": \"linear\", \"factor\": 2.0}", "linear")]
    [InlineData("\"rope_scaling\": {\"rope_type\": \"dynamic\", \"factor\": 2.0}", "dynamic")]
    [InlineData("\"rope_parameters\": {\"full_attention\": {\"rope_type\": \"yarn\"}}", "yarn")]
    public void LlamaArchitecture_refuses_every_other_scaling_by_name(string ropeScaling, string named)
    {
        //Act
        Action act = () => Load(ropeScaling);

        //Assert
        act.Should().Throw<NotSupportedException>().Which.Message.Should().Contain("\"" + named + "\"");
    }

    [Fact]
    public void LlamaArchitecture_refuses_rope_scaling_the_rope_parameters_contradict()
    {
        //Act
        Action act = () => Load("\"rope_parameters\": {\"rope_theta\": 10000.0}, " +
            "\"rope_scaling\": {\"rope_type\": \"llama3\"}");

        //Assert
        act.Should().Throw<NotSupportedException>().Which.Message.Should().Contain("rope_parameters");
    }

    [Fact]
    public void LlamaArchitecture_refuses_a_parameter_that_is_not_a_number()
    {
        //Act
        Action act = () => Load("\"rope_scaling\": {\"rope_type\": \"llama3\", \"factor\": \"eight\"}");

        //Assert
        act.Should().Throw<CheckpointFormatException>().Which.Message.Should().Contain("factor");
    }

    [Fact]
    public void GetGeneratedTensors_is_empty_for_an_unscaled_model()
        => Load("\"rope_scaling\": null").GetGeneratedTensors().Should().BeEmpty();

    [Fact]
    public async Task ConvertAsync_writes_the_factors_first_as_a_float32_tensor_half_a_head_wide()
    {
        //Arrange
        using var checkpoint = new TempCheckpointDirectory("tinyllama-123k");
        checkpoint.RewriteConfig("\"rope_scaling\": null",
            "\"rope_scaling\": {\"rope_type\": \"llama3\", \"factor\": 32.0, \"low_freq_factor\": 1.0, " +
            "\"high_freq_factor\": 4.0, \"original_max_position_embeddings\": 8192}");
        float[] expected = new Llama3RopeScaling(32.0, 1.0, 4.0, 8192.0, 10000.0, 16).ComputeFactors();

        //Act
        using var destination = new MemoryStream();
        ConvertResult result = await GgufConversion.ConvertAsync(checkpoint.DirectoryPath, destination,
            new ConvertOptions { ModelId = "tinyllama-123k" }, TestContext.Current.CancellationToken);
        byte[] produced = destination.ToArray();
        GgufMetadata metadata = await ReadAsync(produced);

        //Assert
        GgufTensorInfo tensor = metadata.Tensors[0];
        tensor.Name.Should().Be("rope_freqs.weight");
        tensor.Type.Should().Be(GgufTensorType.F32);
        tensor.Shape.Should().Equal(8ul);
        tensor.ByteCount.Should().Be(32L);
        long start = metadata.TensorDataOffset + (long)tensor.Offset;
        for (int i = 0; i < expected.Length; i++)
        {
            BinaryPrimitives.ReadSingleLittleEndian(produced.AsSpan((int)start + i * 4)).Should().Be(expected[i]);
        }

        result.TensorCount.Should().Be(22);
        metadata.Tensors.Should().HaveCount(22);
    }

    [Fact]
    public async Task ConvertAsync_writes_no_scaling_key_for_llama3_scaling_and_changes_nothing_else()
    {
        //Arrange
        using var checkpoint = new TempCheckpointDirectory("tinyllama-123k");
        checkpoint.RewriteConfig("\"rope_scaling\": null",
            "\"rope_scaling\": {\"rope_type\": \"llama3\", \"factor\": 8.0}");
        byte[] unscaled = await File.ReadAllBytesAsync(ConvertFixtureFiles.OraclePath("tinyllama-123k", "auto"),
            TestContext.Current.CancellationToken);

        //Act
        using var destination = new MemoryStream();
        await GgufConversion.ConvertAsync(checkpoint.DirectoryPath, destination,
            new ConvertOptions { ModelId = "tinyllama-123k" }, TestContext.Current.CancellationToken);
        GgufMetadata scaled = await ReadAsync(destination.ToArray());
        GgufMetadata oracle = await ReadAsync(unscaled);

        //Assert
        scaled.Keys.Should().Equal(oracle.Keys);
        scaled.Keys.Any(key => key.Contains("rope.scaling", StringComparison.Ordinal)).Should().BeFalse();
        scaled.Tensors.Skip(1).Select(tensor => tensor.Name)
            .Should().Equal(oracle.Tensors.Select(tensor => tensor.Name));
    }

    private static LlamaArchitecture Load(string ropeScaling)
    {
        string json = "{\"architectures\": [\"LlamaForCausalLM\"], \"model_type\": \"llama\", " +
            "\"hidden_size\": 64, \"num_attention_heads\": 4, \"num_hidden_layers\": 2, " + ropeScaling + "}";
        HuggingFaceConfig config = HuggingFaceConfig.Parse(Encoding.UTF8.GetBytes(json), "config.json");
        return new LlamaArchitecture(config, "LlamaForCausalLM");
    }

    private static async Task<GgufMetadata> ReadAsync(byte[] content)
    {
        using var stream = new MemoryStream(content);
        return await GgufMetadata.ReadAsync(stream, null, TestContext.Current.CancellationToken);
    }
}
