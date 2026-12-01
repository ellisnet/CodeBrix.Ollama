using System;
using System.Collections.Generic;
using System.Linq;
using SilverAssertions;
using Xunit;

namespace CodeBrix.Ollama.ModelManager.Tests;

/// <summary>
/// Covers how a SNAC checkpoint's tensors are accounted for before a value is read: what the decoder reads, what
/// it leaves behind on purpose, the two weight-norm namings, and the refusal of everything else - a tensor the
/// layout does not have, one that is missing, one of another shape or type, and a layer named in a way that
/// cannot be read.
/// </summary>
public sealed class SnacCheckpointPlanTests
{
    [Fact]
    public void Create_accounts_for_every_tensor_of_a_24kHz_checkpoint()
    {
        //Arrange
        SnacDecoderLayout layout = SnacTestModel.Snac24kHz();
        List<CheckpointTensor> tensors = SnacTestModel.Descriptors(SnacTestModel.CheckpointInventory(layout, false));

        //Act
        SnacCheckpointPlan plan = SnacCheckpointPlan.Create(tensors, layout, "snac_24khz");

        //Assert - the publisher's file holds 269 tensors: 142 the decoder reads and 127 it leaves behind.
        tensors.Should().HaveCount(269);
        plan.Consumed.Should().HaveCount(142);
        plan.Skipped.Should().HaveCount(127);
        plan.WeightNormNaming.Should().Be("parametrizations");
        plan.Skipped.Should().OnlyContain(name => name.StartsWith("encoder.", StringComparison.Ordinal)
            || name.Contains(".in_proj.", StringComparison.Ordinal));
    }

    [Fact]
    public void Create_plans_the_plain_decoder_state_with_every_weight_folded()
    {
        //Arrange
        SnacDecoderLayout layout = SnacTestModel.Tiny();
        List<CheckpointTensor> tensors = SnacTestModel.Descriptors(SnacTestModel.CheckpointInventory(layout, false));

        //Act
        SnacCheckpointPlan plan = SnacCheckpointPlan.Create(tensors, layout, "tiny");

        //Assert
        plan.Reads.Select(read => read.Name).Should().BeEquivalentTo(SnacTestModel.PlainState(layout).Keys);
        plan.Reads.Where(read => read.Name.EndsWith(".weight", StringComparison.Ordinal)
                && !read.Name.EndsWith("codebook.weight", StringComparison.Ordinal))
            .Should().OnlyContain(read => read.IsFolded);
        SnacPlannedTensor upsample = plan.Reads.Single(read => read.Name == "decoder.model.2.block.1.weight");
        upsample.Source.Name.Should().Be("decoder.model.2.block.1.parametrizations.weight.original1");
        upsample.Magnitude.Name.Should().Be("decoder.model.2.block.1.parametrizations.weight.original0");
        plan.Reads.Single(read => read.Name == "quantizer.quantizers.0.codebook.weight").IsFolded.Should().BeFalse();
        (plan.Consumed.Count + plan.Skipped.Count).Should().Be(tensors.Count);
    }

    [Fact]
    public void Create_reads_the_older_weight_g_and_weight_v_naming()
    {
        //Arrange
        SnacDecoderLayout layout = SnacTestModel.Tiny();
        List<CheckpointTensor> tensors = SnacTestModel.Descriptors(SnacTestModel.CheckpointInventory(layout, true));

        //Act
        SnacCheckpointPlan plan = SnacCheckpointPlan.Create(tensors, layout, "tiny");

        //Assert
        plan.WeightNormNaming.Should().Be("weight_g/weight_v");
        plan.Reads.Single(read => read.Name == "decoder.model.1.weight").Magnitude.Name
            .Should().Be("decoder.model.1.weight_g");
    }

    [Fact]
    public void Create_reads_a_checkpoint_that_names_some_layers_each_way()
    {
        //Arrange
        SnacDecoderLayout layout = SnacTestModel.Tiny();
        List<KeyValuePair<string, long[]>> inventory = SnacTestModel.CheckpointInventory(layout, false);
        Rename(inventory, "decoder.model.1.parametrizations.weight.original0", "decoder.model.1.weight_g");
        Rename(inventory, "decoder.model.1.parametrizations.weight.original1", "decoder.model.1.weight_v");

        //Act
        SnacCheckpointPlan plan = SnacCheckpointPlan.Create(SnacTestModel.Descriptors(inventory), layout, "tiny");

        //Assert
        plan.WeightNormNaming.Should().Be("mixed");
    }

    [Fact]
    public void Create_accepts_a_checkpoint_without_its_encoder()
    {
        //Arrange
        SnacDecoderLayout layout = SnacTestModel.Tiny();
        List<CheckpointTensor> tensors = SnacTestModel.Descriptors(
            SnacTestModel.CheckpointInventory(layout, false, includeSkipped: false));

        //Act
        SnacCheckpointPlan plan = SnacCheckpointPlan.Create(tensors, layout, "tiny");

        //Assert
        plan.Skipped.Should().BeEmpty();
        plan.Consumed.Should().HaveCount(tensors.Count);
    }

    [Theory]
    [InlineData("decoder.model.99.alpha")]
    [InlineData("decoder.model.2.block.2.linear.bias")]
    [InlineData("encoder.block.1.block.0.block.1.weight")]
    [InlineData("quantizer.quantizers.2.codebook.weight")]
    public void Create_refuses_a_tensor_the_model_does_not_have(string extra)
    {
        //Arrange
        SnacDecoderLayout layout = SnacTestModel.Tiny();
        List<KeyValuePair<string, long[]>> inventory = SnacTestModel.CheckpointInventory(layout, false);
        inventory.Add(new KeyValuePair<string, long[]>(extra, new long[] { 1, 2, 1 }));

        //Act
        Action act = () => SnacCheckpointPlan.Create(SnacTestModel.Descriptors(inventory), layout, "tiny");

        //Assert
        act.Should().Throw<CheckpointFormatException>().Which.Message.Should().Contain("\"" + extra + "\"")
            .And.Contain("does not have");
    }

    [Theory]
    [InlineData("decoder.model.1.bias")]
    [InlineData("decoder.model.4.alpha")]
    [InlineData("decoder.model.3.block.4.block.2.alpha")]
    [InlineData("quantizer.quantizers.1.codebook.weight")]
    public void Create_refuses_a_checkpoint_missing_a_tensor_the_decoder_reads(string missing)
    {
        //Arrange
        SnacDecoderLayout layout = SnacTestModel.Tiny();
        List<KeyValuePair<string, long[]>> inventory = SnacTestModel.CheckpointInventory(layout, false);
        inventory.RemoveAll(entry => entry.Key == missing);

        //Act
        Action act = () => SnacCheckpointPlan.Create(SnacTestModel.Descriptors(inventory), layout, "tiny");

        //Assert
        act.Should().Throw<CheckpointFormatException>().Which.Message.Should().Contain(missing);
    }

    [Fact]
    public void Create_refuses_a_checkpoint_with_no_weight_for_a_decoder_layer()
    {
        //Arrange
        SnacDecoderLayout layout = SnacTestModel.Tiny();
        List<KeyValuePair<string, long[]>> inventory = SnacTestModel.CheckpointInventory(layout, false);
        inventory.RemoveAll(entry => entry.Key.StartsWith("decoder.model.1.parametrizations.", StringComparison.Ordinal));

        //Act
        Action act = () => SnacCheckpointPlan.Create(SnacTestModel.Descriptors(inventory), layout, "tiny");

        //Assert
        act.Should().Throw<CheckpointFormatException>().Which.Message
            .Should().Contain("no weight for the layer decoder.model.1");
    }

    [Theory]
    [InlineData("decoder.model.1.parametrizations.weight.original0")]
    [InlineData("encoder.block.0.parametrizations.weight.original1")]
    public void Create_refuses_half_of_a_weight_norm_pair(string missing)
    {
        //Arrange
        SnacDecoderLayout layout = SnacTestModel.Tiny();
        List<KeyValuePair<string, long[]>> inventory = SnacTestModel.CheckpointInventory(layout, false);
        inventory.RemoveAll(entry => entry.Key == missing);

        //Act
        Action act = () => SnacCheckpointPlan.Create(SnacTestModel.Descriptors(inventory), layout, "tiny");

        //Assert
        act.Should().Throw<CheckpointFormatException>().Which.Message.Should().Contain("not the other half");
    }

    [Fact]
    public void Create_refuses_a_layer_named_both_ways()
    {
        //Arrange
        SnacDecoderLayout layout = SnacTestModel.Tiny();
        List<KeyValuePair<string, long[]>> inventory = SnacTestModel.CheckpointInventory(layout, false);
        inventory.Add(new KeyValuePair<string, long[]>("decoder.model.1.weight_g", new long[] { 8, 1, 1 }));
        inventory.Add(new KeyValuePair<string, long[]>("decoder.model.1.weight_v", new long[] { 8, 8, 1 }));

        //Act
        Action act = () => SnacCheckpointPlan.Create(SnacTestModel.Descriptors(inventory), layout, "tiny");

        //Assert
        act.Should().Throw<CheckpointFormatException>().Which.Message.Should().Contain("both ways");
    }

    [Theory]
    [InlineData("quantizer.quantizers.0.codebook.weight", "[5, 2]")]
    [InlineData("decoder.model.2.block.1.parametrizations.weight.original1", "[8, 4, 4]")]
    [InlineData("decoder.model.2.block.1.parametrizations.weight.original0", "[8, 1, 1]")]
    [InlineData("encoder.block.1.block.4.parametrizations.weight.original1", "[4, 2, 4]")]
    public void Create_refuses_a_tensor_of_another_shape(string name, string expected)
    {
        //Arrange
        SnacDecoderLayout layout = SnacTestModel.Tiny();
        List<KeyValuePair<string, long[]>> inventory = SnacTestModel.CheckpointInventory(layout, false);
        int index = inventory.FindIndex(entry => entry.Key == name);
        long[] shape = inventory[index].Value.ToArray();
        shape[0]++;
        inventory[index] = new KeyValuePair<string, long[]>(name, shape);

        //Act
        Action act = () => SnacCheckpointPlan.Create(SnacTestModel.Descriptors(inventory), layout, "tiny");

        //Assert
        act.Should().Throw<CheckpointFormatException>().Which.Message.Should().Contain(name)
            .And.Contain("has " + expected);
    }

    [Fact]
    public void Create_refuses_a_checkpoint_that_is_not_single_precision()
    {
        //Arrange
        SnacDecoderLayout layout = SnacTestModel.Tiny();
        List<CheckpointTensor> tensors = SnacTestModel.Descriptors(
            SnacTestModel.CheckpointInventory(layout, false), CheckpointDataType.F16);

        //Act
        Action act = () => SnacCheckpointPlan.Create(tensors, layout, "tiny");

        //Assert
        act.Should().Throw<CheckpointFormatException>().Which.Message.Should().Contain("F32");
    }

    [Fact]
    public void Create_refuses_a_tensor_named_twice()
    {
        //Arrange
        SnacDecoderLayout layout = SnacTestModel.Tiny();
        List<KeyValuePair<string, long[]>> inventory = SnacTestModel.CheckpointInventory(layout, false);
        inventory.Add(inventory[0]);

        //Act
        Action act = () => SnacCheckpointPlan.Create(SnacTestModel.Descriptors(inventory), layout, "tiny");

        //Assert
        act.Should().Throw<CheckpointFormatException>().Which.Message.Should().Contain("twice");
    }

    private static void Rename(List<KeyValuePair<string, long[]>> inventory, string from, string to)
    {
        int index = inventory.FindIndex(entry => entry.Key == from);
        inventory[index] = new KeyValuePair<string, long[]>(to, inventory[index].Value);
    }
}
