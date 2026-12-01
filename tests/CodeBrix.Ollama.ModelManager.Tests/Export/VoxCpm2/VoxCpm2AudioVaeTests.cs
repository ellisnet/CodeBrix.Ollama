using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using CodeBrix.Ollama.Core;
using SilverAssertions;
using Xunit;

namespace CodeBrix.Ollama.ModelManager.Tests;

/// <summary>
/// Covers the audio VAE side of the VoxCPM2 export: <c>audiovae.pth</c> read through the restricted reader with its
/// state dictionary one level down, the weight-norm fold taken per OUTPUT channel of a convolution and per INPUT
/// channel of a transposed one, the boundaries read as integers, and the decoder graph - its causal padding, its
/// strides, the sample-rate conditioning row it selects, its snakes and its output.
/// </summary>
public sealed class VoxCpm2AudioVaeTests
{
    private static VoxCpm2Config Tiny() => VoxCpm2Config.Parse(VoxCpm2TestModel.TinyConfigJson(), "tiny");

    [Fact]
    public async Task OpenAsync_with_a_state_key_reads_the_nested_state_dictionary_and_drops_the_metadata()
    {
        //Arrange
        using var directory = new TempStoreDirectory();
        string path = Path.Combine(directory.DirectoryPath, "audiovae.pth");
        List<KeyValuePair<string, long[]>> inventory = VoxCpm2TestModel.AudioVaeInventory();
        VoxCpm2TestModel.WriteAudioVaePth(path, inventory);

        //Act
        using PyTorchZipReader reader = await PyTorchZipReader.OpenAsync(path, "state_dict",
            TestContext.Current.CancellationToken);

        //Assert
        reader.Tensors.Select(tensor => tensor.Name).Should().Equal(inventory.Select(entry => entry.Key));
        reader.Tensors.Single(tensor => tensor.Name == "decoder.sr_bin_boundaries").DataType
            .Should().Be(CheckpointDataType.I32);
        reader.ArchivePrefix.Should().Be("vae/");
    }

    [Fact]
    public async Task OpenAsync_without_a_state_key_refuses_the_nested_shape_as_it_always_has()
    {
        //Arrange
        using var directory = new TempStoreDirectory();
        string path = Path.Combine(directory.DirectoryPath, "audiovae.pth");
        VoxCpm2TestModel.WriteAudioVaePth(path, VoxCpm2TestModel.AudioVaeInventory());

        //Act
        Func<Task> act = () => PyTorchZipReader.OpenAsync(path, TestContext.Current.CancellationToken);

        //Assert
        (await act.Should().ThrowAsync<CheckpointFormatException>()).Which.Message.Should().Contain("\"metadata\"");
    }

    [Fact]
    public async Task OpenAsync_with_a_state_key_reads_a_flat_state_dictionary_too()
    {
        //Arrange - checkpoint.get("state_dict", checkpoint): a file without the key is its own state dictionary.
        using var directory = new TempStoreDirectory();
        string path = Path.Combine(directory.DirectoryPath, "audiovae.pth");
        List<KeyValuePair<string, long[]>> inventory = VoxCpm2TestModel.AudioVaeInventory(includeEncoder: false);
        VoxCpm2TestModel.WriteAudioVaePth(path, inventory, nested: false);

        //Act
        using PyTorchZipReader reader = await PyTorchZipReader.OpenAsync(path, "state_dict",
            TestContext.Current.CancellationToken);

        //Assert
        reader.Tensors.Should().HaveCount(inventory.Count);
    }

    [Fact]
    public async Task ReadAsync_folds_a_convolution_per_output_channel_and_a_transposed_one_per_input_channel()
    {
        //Arrange
        using var directory = new TempStoreDirectory();
        string path = Path.Combine(directory.DirectoryPath, "audiovae.pth");
        VoxCpm2TestModel.WriteAudioVaePth(path, VoxCpm2TestModel.AudioVaeInventory());
        using PyTorchZipReader reader = await PyTorchZipReader.OpenAsync(path, "state_dict",
            TestContext.Current.CancellationToken);
        VoxCpm2CheckpointPlan plan = VoxCpm2CheckpointPlan.CreateAudioVae(reader.Tensors,
            new VoxCpm2AudioVaeLayout(Tiny().AudioVae), "audiovae.pth");
        var weights = new VoxCpm2CheckpointWeights(reader, plan, "audiovae.pth");

        //Act
        float[] conv = await weights.ReadAsync("decoder.model.1.weight", TestContext.Current.CancellationToken);
        float[] transposed = await weights.ReadAsync("decoder.model.3.block.1.weight",
            TestContext.Current.CancellationToken);
        long[] boundaries = await weights.ReadIntegersAsync("decoder.sr_bin_boundaries",
            TestContext.Current.CancellationToken);

        //Assert - [out 8, in 8, k 1] per output row; [in 4, out 2, k 6] per input row, each row of 12 values.
        Expect(conv, "decoder.model.1", 8, 8);
        Expect(transposed, "decoder.model.3.block.1", 4, 12);
        plan.Find("decoder.model.3.block.1.weight").Magnitude.Shape.Should().Equal(4, 1, 1);
        boundaries.Should().Equal(20000, 30000, 40000);
    }

    [Fact]
    public async Task Build_writes_the_causal_decoder_with_every_convolution_attribute_stated()
    {
        //Act
        OnnxModelProto model = await BuildAsync();

        //Assert
        model.Graph.Inputs.Select(VoxCpm2GraphBuilderTests.Describe).Should()
            .Equal("latents float [batch, 8, latent_frames]");
        model.Graph.Outputs.Select(VoxCpm2GraphBuilderTests.Describe).Should()
            .Equal("audio float [batch, 1, 6*latent_frames]");
        Conv(model, "decoder.model.0.Conv").Should().Be("d1 g8 k7 p6,0 s1");
        Conv(model, "decoder.model.1.Conv").Should().Be("d1 g1 k1 p0,0 s1");
        Conv(model, "decoder.model.2.block.1.ConvTranspose").Should().Be("d1 g1 k4 o0 p0,2 s2");
        Conv(model, "decoder.model.3.block.1.ConvTranspose").Should().Be("d1 g1 k6 o0 p0,3 s3");
        Conv(model, "decoder.model.2.block.2.block.1.Conv").Should().Be("d1 g4 k7 p6,0 s1");
        Conv(model, "decoder.model.2.block.3.block.1.Conv").Should().Be("d3 g4 k7 p18,0 s1");
        Conv(model, "decoder.model.3.block.4.block.1.Conv").Should().Be("d9 g2 k7 p54,0 s1");
        Conv(model, "decoder.model.3.block.4.block.3.Conv").Should().Be("d1 g1 k1 p0,0 s1");
        Conv(model, "decoder.model.5.Conv").Should().Be("d1 g1 k7 p6,0 s1");
        model.Graph.Nodes.Last().OpType.Should().Be("Tanh");
        model.Graph.Nodes.Last().Outputs.Should().Equal("audio");
        model.OpsetImports.Select(set => set.Domain + ":" + set.Version).Should().Equal(":17");
        VoxCpm2GraphBuilderTests.RequireWellFormed(model);
    }

    [Fact]
    public async Task Build_conditions_each_block_on_row_three_for_48_kHz()
    {
        //Arrange
        VoxCpm2MemoryWeights weights = VoxCpm2MemoryWeights.AudioVae();

        //Act
        OnnxModelProto model = await BuildAsync(weights);

        //Assert - the affine sits in front of the block's snake and reads row 3 of each [4, in] table.
        float[] table = weights.Peek("decoder.sr_cond_model.3.scale_embed.weight");
        VoxCpm2GraphBuilderTests.Floats(model.Graph.FindInitializer("decoder.sr_cond_model.3.scale_embed.row3"))
            .Should().Equal(table.Skip(3 * 4).Take(4));
        model.Graph.FindInitializer("decoder.sr_cond_model.3.bias_embed.row3").Dimensions.Should().Equal(1, 4, 1);
        int affine = model.Graph.Nodes.FindIndex(node => node.Name == "decoder.sr_cond_model.2.Add");
        model.Graph.Nodes[affine + 1].Name.Should().Be("decoder.model.2.block.0.alpha_x.Mul");
        weights.Names.Except(weights.Read).Should().BeEmpty("every decoder tensor is used");
    }

    [Fact]
    public async Task Build_works_out_each_snakes_reciprocal_in_single_precision()
    {
        //Arrange
        VoxCpm2MemoryWeights weights = VoxCpm2MemoryWeights.AudioVae();

        //Act
        OnnxModelProto model = await BuildAsync(weights);

        //Assert
        float[] alpha = weights.Peek("decoder.model.4.alpha");
        float[] reciprocal = VoxCpm2GraphBuilderTests.Floats(model.Graph.FindInitializer("decoder.model.4.alpha_reciprocal"));
        reciprocal.Should().Equal(alpha.Select(value => 1f / (value + 1e-9f)));
    }

    [Fact]
    public async Task Build_refuses_boundaries_that_are_not_the_configurations()
    {
        //Arrange - the configuration says 16000 is the top boundary; the checkpoint carries 40000.
        VoxCpm2Config config = VoxCpm2Config.Parse(VoxCpm2TestModel.TinyConfigJson(audioVae: VoxCpm2TestModel
            .TinyAudioVaeJson().Replace("40000]", "16000]", StringComparison.Ordinal)), "tiny");
        var builder = new VoxCpm2AudioVaeGraphBuilder(new VoxCpm2AudioVaeLayout(config.AudioVae),
            VoxCpm2MemoryWeights.AudioVae());
        await using VoxCpm2GraphWriter writer = VoxCpm2GraphWriter.Create("vae", "vae", null, null);

        //Act
        Func<Task> act = () => builder.BuildAsync(writer, TestContext.Current.CancellationToken);

        //Assert
        (await act.Should().ThrowAsync<CheckpointFormatException>()).Which.Message.Should().Contain("sr_bin_boundaries");
    }

    private static async Task<OnnxModelProto> BuildAsync(VoxCpm2MemoryWeights weights = null)
    {
        var builder = new VoxCpm2AudioVaeGraphBuilder(new VoxCpm2AudioVaeLayout(Tiny().AudioVae),
            weights ?? VoxCpm2MemoryWeights.AudioVae());
        await using VoxCpm2GraphWriter writer = VoxCpm2GraphWriter.Create("vae", "vae", null, null);
        await builder.BuildAsync(writer, TestContext.Current.CancellationToken);
        builder.Bucket.Should().Be(3);
        return writer.Finish("1.2.3.4");
    }

    private static string Conv(OnnxModelProto model, string name)
    {
        OnnxNodeProto node = model.Graph.Nodes.Single(candidate => candidate.Name == name);
        var parts = new List<string>();
        foreach (OnnxAttributeProto attribute in node.Attributes)
        {
            string value = attribute.Int.HasValue ? attribute.Int.Value.ToString() : string.Join(",", attribute.Ints);
            parts.Add(attribute.Name switch
            {
                "dilations" => "d" + value,
                "group" => "g" + value,
                "kernel_shape" => "k" + value,
                "output_padding" => "o" + value,
                "pads" => "p" + value,
                "strides" => "s" + value,
                _ => attribute.Name + value
            });
        }

        return string.Join(" ", parts);
    }

    private static void Expect(float[] folded, string module, int rows, int rowLength)
    {
        float[] v = VoxCpm2TestModel.Values(module + ".weight_v", rows * rowLength);
        float[] g = VoxCpm2TestModel.Values(module + ".weight_g", rows);
        for (int row = 0; row < rows; row++)
        {
            double norm = Math.Sqrt(Enumerable.Range(row * rowLength, rowLength).Sum(i => (double)v[i] * v[i]));
            for (int i = row * rowLength; i < (row + 1) * rowLength; i++)
            {
                folded[i].Should().BeApproximately((float)(g[row] * v[i] / norm), 1e-6f);
            }
        }
    }
}
