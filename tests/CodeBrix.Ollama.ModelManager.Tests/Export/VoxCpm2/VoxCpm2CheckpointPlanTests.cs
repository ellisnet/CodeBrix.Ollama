using System;
using System.Collections.Generic;
using System.Linq;
using SilverAssertions;
using Xunit;

namespace CodeBrix.Ollama.ModelManager.Tests;

/// <summary>
/// Holds <see cref="VoxCpm2CheckpointPlan"/> to the publisher's tensor inventories: the 577 tensors of the published
/// <c>model.safetensors</c> and the 312 of <c>audiovae.pth</c> are accepted exactly, every one accounted for, and a
/// tensor that is missing, unknown, of another shape or of the wrong type is refused before a value is read.
/// </summary>
/// <remarks>
/// The inventories come from <see cref="VoxCpm2TestModel"/>, written from the publisher's module tree independently
/// of the exporter's own layout, so these tests check the layout rather than restate it.
/// </remarks>
public sealed class VoxCpm2CheckpointPlanTests
{
    private static readonly Lazy<VoxCpm2Config> Published =
        new Lazy<VoxCpm2Config>(() => VoxCpm2Config.Parse(VoxCpm2TestModel.PublishedConfigJson, "config.json"));

    private static VoxCpm2Config Tiny() => VoxCpm2Config.Parse(VoxCpm2TestModel.TinyConfigJson(), "tiny");

    [Fact]
    public void CreateModel_accepts_the_577_tensors_of_the_published_checkpoint_and_reads_every_one()
    {
        //Arrange
        List<CheckpointTensor> tensors = Descriptors(VoxCpm2TestModel.ModelInventory(VoxCpm2TestModel.Shape.Published()),
            CheckpointDataType.BF16);

        //Act
        VoxCpm2CheckpointPlan plan = VoxCpm2CheckpointPlan.CreateModel(tensors, Published.Value, "model.safetensors");

        //Assert
        tensors.Should().HaveCount(577);
        plan.Consumed.Should().HaveCount(577);
        plan.Skipped.Should().BeEmpty();
        plan.DataTypes.Should().Be("BF16");
        plan.WeightNormNaming.Should().BeNull();
        plan.Reads.Sum(read => read.ElementCount).Should().Be(2_290_004_544L);
    }

    [Fact]
    public void CreateModel_counts_each_part_as_the_spec_does()
    {
        //Arrange
        List<CheckpointTensor> tensors = Descriptors(VoxCpm2TestModel.ModelInventory(VoxCpm2TestModel.Shape.Published()),
            CheckpointDataType.BF16);

        //Act
        VoxCpm2CheckpointPlan plan = VoxCpm2CheckpointPlan.CreateModel(tensors, Published.Value, "model.safetensors");

        //Assert - base 254, residual 73, encoder 112, decoder 123, 15 others.
        plan.Consumed.Count(name => name.StartsWith("base_lm.", StringComparison.Ordinal)).Should().Be(254);
        plan.Consumed.Count(name => name.StartsWith("residual_lm.", StringComparison.Ordinal)).Should().Be(73);
        plan.Consumed.Count(name => name.StartsWith("feat_encoder.", StringComparison.Ordinal)).Should().Be(112);
        plan.Consumed.Count(name => name.StartsWith("feat_decoder.", StringComparison.Ordinal)).Should().Be(123);
        Sum(plan, "base_lm.").Should().Be(1_471_744_000L);
        Sum(plan, "residual_lm.").Should().Be(377_522_176L);
        Sum(plan, "feat_encoder.").Should().Be(207_711_232L);
        Sum(plan, "feat_decoder.estimator.").Should().Be(212_040_768L);
    }

    [Fact]
    public void CreateModel_refuses_a_tensor_the_model_does_not_have()
    {
        //Arrange
        List<KeyValuePair<string, long[]>> inventory = VoxCpm2TestModel.ModelInventory();
        inventory.Add(new KeyValuePair<string, long[]>("lm_head.weight", new long[] { 40, 64 }));

        //Act
        Action act = () => VoxCpm2CheckpointPlan.CreateModel(Descriptors(inventory, CheckpointDataType.BF16), Tiny(),
            "model.safetensors");

        //Assert
        act.Should().Throw<CheckpointFormatException>().Which.Message.Should().Contain("\"lm_head.weight\"");
    }

    [Fact]
    public void CreateModel_refuses_a_missing_tensor()
    {
        //Arrange
        List<KeyValuePair<string, long[]>> inventory = VoxCpm2TestModel.ModelInventory();
        inventory.RemoveAll(entry => entry.Key == "stop_head.weight");

        //Act
        Action act = () => VoxCpm2CheckpointPlan.CreateModel(Descriptors(inventory, CheckpointDataType.BF16), Tiny(),
            "model.safetensors");

        //Assert
        act.Should().Throw<CheckpointFormatException>().Which.Message.Should().Contain("stop_head.weight");
    }

    [Fact]
    public void CreateModel_refuses_a_tensor_of_another_shape()
    {
        //Arrange
        List<KeyValuePair<string, long[]>> inventory = VoxCpm2TestModel.ModelInventory();
        int index = inventory.FindIndex(entry => entry.Key == "base_lm.layers.1.self_attn.k_proj.weight");
        inventory[index] = new KeyValuePair<string, long[]>(inventory[index].Key, new long[] { 64, 64 });

        //Act
        Action act = () => VoxCpm2CheckpointPlan.CreateModel(Descriptors(inventory, CheckpointDataType.BF16), Tiny(),
            "model.safetensors");

        //Assert
        act.Should().Throw<CheckpointFormatException>().Which.Message.Should().Contain("[64, 64]");
    }

    [Fact]
    public void CreateModel_refuses_an_integer_weight()
    {
        //Act
        Action act = () => VoxCpm2CheckpointPlan.CreateModel(
            Descriptors(VoxCpm2TestModel.ModelInventory(), CheckpointDataType.I8), Tiny(), "model.safetensors");

        //Assert
        act.Should().Throw<CheckpointFormatException>().Which.Message.Should().Contain("BF16, F16 and F32");
    }

    [Fact]
    public void CreateModel_refuses_a_tensor_named_twice()
    {
        //Arrange
        List<KeyValuePair<string, long[]>> inventory = VoxCpm2TestModel.ModelInventory();
        inventory.Add(inventory[0]);

        //Act
        Action act = () => VoxCpm2CheckpointPlan.CreateModel(Descriptors(inventory, CheckpointDataType.BF16), Tiny(),
            "model.safetensors");

        //Assert
        act.Should().Throw<CheckpointFormatException>().Which.Message.Should().Contain("twice");
    }

    [Fact]
    public void CreateAudioVae_accepts_the_312_tensors_of_the_published_audio_vae()
    {
        //Arrange
        VoxCpm2TestModel.Shape shape = VoxCpm2TestModel.Shape.Published();
        List<CheckpointTensor> tensors = AudioVaeDescriptors(VoxCpm2TestModel.AudioVaeInventory(shape));
        var layout = new VoxCpm2AudioVaeLayout(Published.Value.AudioVae);

        //Act
        VoxCpm2CheckpointPlan plan = VoxCpm2CheckpointPlan.CreateAudioVae(tensors, layout, "audiovae.pth");

        //Assert - the decoder's 191 tensors are read (its 45 weight-normalized layers folded into 45 weights), the
        //encoder's 121 recognised and left behind.
        tensors.Should().HaveCount(312);
        plan.Consumed.Should().HaveCount(191);
        plan.Skipped.Should().HaveCount(121);
        plan.Skipped.Should().OnlyContain(name => name.StartsWith("encoder.", StringComparison.Ordinal));
        plan.WeightNormNaming.Should().Be("weight_g/weight_v");
        plan.Reads.Count(read => read.IsFolded).Should().Be(45);
        plan.Reads.Where(read => read.Source.DataType == CheckpointDataType.F32).Sum(read =>
                read.ElementCount + (read.IsFolded ? read.Magnitude.ElementCount : 0))
            .Should().Be(45_778_882L);
    }

    [Fact]
    public void CreateAudioVae_reads_a_file_without_its_encoder()
    {
        //Arrange
        List<CheckpointTensor> tensors = AudioVaeDescriptors(VoxCpm2TestModel.AudioVaeInventory(includeEncoder: false));

        //Act
        VoxCpm2CheckpointPlan plan = VoxCpm2CheckpointPlan.CreateAudioVae(tensors,
            new VoxCpm2AudioVaeLayout(Tiny().AudioVae), "audiovae.pth");

        //Assert
        plan.Skipped.Should().BeEmpty();
        plan.Reads.Select(read => read.Name).Should().Contain("decoder.model.2.block.1.weight");
    }

    [Fact]
    public void CreateAudioVae_refuses_a_missing_decoder_weight()
    {
        //Arrange
        List<KeyValuePair<string, long[]>> inventory = VoxCpm2TestModel.AudioVaeInventory();
        inventory.RemoveAll(entry => entry.Key.StartsWith("decoder.model.3.block.4.block.3.weight", StringComparison.Ordinal));

        //Act
        Action act = () => VoxCpm2CheckpointPlan.CreateAudioVae(AudioVaeDescriptors(inventory),
            new VoxCpm2AudioVaeLayout(Tiny().AudioVae), "audiovae.pth");

        //Assert
        act.Should().Throw<CheckpointFormatException>().Which.Message.Should().Contain("decoder.model.3.block.4.block.3");
    }

    [Fact]
    public void CreateAudioVae_refuses_half_of_a_weight_normalized_pair()
    {
        //Arrange
        List<KeyValuePair<string, long[]>> inventory = VoxCpm2TestModel.AudioVaeInventory();
        inventory.RemoveAll(entry => entry.Key == "decoder.model.1.weight_g");

        //Act
        Action act = () => VoxCpm2CheckpointPlan.CreateAudioVae(AudioVaeDescriptors(inventory),
            new VoxCpm2AudioVaeLayout(Tiny().AudioVae), "audiovae.pth");

        //Assert
        act.Should().Throw<CheckpointFormatException>().Which.Message.Should().Contain("other half");
    }

    [Fact]
    public void CreateAudioVae_refuses_a_layer_named_both_ways()
    {
        //Arrange
        List<KeyValuePair<string, long[]>> inventory = VoxCpm2TestModel.AudioVaeInventory();
        inventory.Add(new KeyValuePair<string, long[]>("decoder.model.1.parametrizations.weight.original0",
            new long[] { 8, 1, 1 }));

        //Act
        Action act = () => VoxCpm2CheckpointPlan.CreateAudioVae(AudioVaeDescriptors(inventory),
            new VoxCpm2AudioVaeLayout(Tiny().AudioVae), "audiovae.pth");

        //Assert
        act.Should().Throw<CheckpointFormatException>().Which.Message.Should().Contain("both ways");
    }

    [Fact]
    public void CreateAudioVae_refuses_an_unknown_tensor_and_an_encoder_tensor_of_another_shape()
    {
        //Arrange
        List<KeyValuePair<string, long[]>> unknown = VoxCpm2TestModel.AudioVaeInventory();
        unknown.Add(new KeyValuePair<string, long[]>("decoder.model.9.alpha", new long[] { 1, 2, 1 }));
        List<KeyValuePair<string, long[]>> reshaped = VoxCpm2TestModel.AudioVaeInventory();
        int index = reshaped.FindIndex(entry => entry.Key == "encoder.fc_mu.weight_v");
        reshaped[index] = new KeyValuePair<string, long[]>(reshaped[index].Key, new long[] { 8, 16, 5 });
        var layout = new VoxCpm2AudioVaeLayout(Tiny().AudioVae);

        //Act
        Action first = () => VoxCpm2CheckpointPlan.CreateAudioVae(AudioVaeDescriptors(unknown), layout, "audiovae.pth");
        Action second = () => VoxCpm2CheckpointPlan.CreateAudioVae(AudioVaeDescriptors(reshaped), layout, "audiovae.pth");

        //Assert
        first.Should().Throw<CheckpointFormatException>().Which.Message.Should().Contain("decoder.model.9.alpha");
        second.Should().Throw<CheckpointFormatException>().Which.Message.Should().Contain("[8, 16, 5]");
    }

    [Fact]
    public void CreateAudioVae_refuses_boundaries_that_are_not_integers()
    {
        //Arrange
        List<CheckpointTensor> tensors = AudioVaeDescriptors(VoxCpm2TestModel.AudioVaeInventory())
            .Select(tensor => tensor.Name == "decoder.sr_bin_boundaries"
                ? new CheckpointTensor(tensor.Name, CheckpointDataType.F32, tensor.Shape, 0)
                : tensor)
            .ToList();

        //Act
        Action act = () => VoxCpm2CheckpointPlan.CreateAudioVae(tensors, new VoxCpm2AudioVaeLayout(Tiny().AudioVae),
            "audiovae.pth");

        //Assert
        act.Should().Throw<CheckpointFormatException>().Which.Message.Should().Contain("integers");
    }

    [Fact]
    public void The_published_decoder_needs_twenty_one_latent_frames_of_history()
    {
        //Act
        var layout = new VoxCpm2AudioVaeLayout(Published.Value.AudioVae);

        //Assert - worked back by hand from the final seven-tap convolution through the six upsampling blocks.
        layout.LeftContextFrames.Should().Be(21);
        layout.SamplesPerFrame.Should().Be(1920);
        layout.Blocks.Select(block => block.Upsample.Pads[1]).Should().Equal(8, 6, 5, 2, 2, 2);
        layout.Blocks.Select(block => block.Upsample.Kernel).Should().Equal(16, 12, 10, 4, 4, 4);
        layout.Blocks.Select(block => block.InChannels).Should().Equal(2048, 1024, 512, 256, 128, 64);
        layout.Blocks[0].ResidualUnits.Select(unit => unit.DilatedConv.Pads[0]).Should().Equal(6, 18, 54);
        layout.InputDepthwiseConv.Pads.Should().Equal(6, 0);
        layout.FinalConv.Module.Should().Be("decoder.model.9");
        layout.TanhModule.Should().Be("decoder.model.10");
    }

    private static long Sum(VoxCpm2CheckpointPlan plan, string prefix)
        => plan.Reads.Where(read => read.Name.StartsWith(prefix, StringComparison.Ordinal))
            .Sum(read => read.ElementCount);

    internal static List<CheckpointTensor> Descriptors(IEnumerable<KeyValuePair<string, long[]>> inventory,
        CheckpointDataType dataType)
        => inventory.Select(entry => new CheckpointTensor(entry.Key, dataType, entry.Value, 0)).ToList();

    internal static List<CheckpointTensor> AudioVaeDescriptors(IEnumerable<KeyValuePair<string, long[]>> inventory)
        => inventory.Select(entry => new CheckpointTensor(entry.Key,
                entry.Key.EndsWith("sr_bin_boundaries", StringComparison.Ordinal)
                    ? CheckpointDataType.I32
                    : CheckpointDataType.F32,
                entry.Value, 0))
            .ToList();
}
