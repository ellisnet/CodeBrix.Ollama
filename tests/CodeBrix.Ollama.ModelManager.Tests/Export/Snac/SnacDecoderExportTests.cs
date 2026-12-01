using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Threading.Tasks;
using CodeBrix.Ollama.Core;
using SilverAssertions;
using Xunit;

namespace CodeBrix.Ollama.ModelManager.Tests;

/// <summary>
/// Covers the <see cref="ExportRoute.SnacDecoder"/> route end to end on a tiny synthetic SNAC model, with no
/// Python anywhere: a bundle imported into a store, exported, and the derived bundle read back - the graph, the
/// folded weights in it, <c>snac_decoder.json</c> and the provenance - from a safetensors checkpoint and from a
/// PyTorch zip pickle carrying the <c>_metadata</c> attribute <c>torch.save</c> writes, and every refusal the
/// route makes before it writes anything.
/// </summary>
public sealed class SnacDecoderExportTests
{
    private const string SourceName = "local/test/snac:latest";

    [Fact]
    public async Task ExportToOnnxAsync_with_SnacDecoder_writes_the_decoder_graph_and_its_metadata()
    {
        //Arrange
        using var directory = new TempStoreDirectory();
        using var store = new ModelStore(CreateOptions(directory));
        await ImportAsync(store, directory, "model.safetensors");

        //Act
        ExportResult result = await store.ExportToOnnxAsync(SourceName,
            new ExportOptions { Route = ExportRoute.SnacDecoder }, null, TestContext.Current.CancellationToken);

        //Assert
        result.Name.Should().Be("local/test/snac:onnx");
        result.RouteUsed.Should().Be(ExportRoute.SnacDecoder);
        result.Tool.Should().Be("CodeBrix.Ollama.ModelManager");
        result.ToolVersion.Should().Be(typeof(ModelStore).Assembly.GetName().Version.ToString());
        result.Files.Should().Equal("snac_decoder.json", "snac_decoder.onnx");

        OnnxModel graph = await ReadGraphAsync(store, result.Name);
        graph.Graph.Inputs.Select(input => input.Name).Should().Equal("codes_0", "codes_1", "noise_0", "noise_1");
        graph.Graph.Outputs.Select(output => output.Name).Should().Equal("audio");
        graph.Proto.ProducerVersion.Should().Be(result.ToolVersion);
    }

    [Fact]
    public async Task ExportToOnnxAsync_with_SnacDecoder_folds_each_weight_from_the_checkpoints_two_halves()
    {
        //Arrange
        using var directory = new TempStoreDirectory();
        using var store = new ModelStore(CreateOptions(directory));
        await ImportAsync(store, directory, "model.safetensors");
        const string module = "decoder.model.2.block.1";
        long[] shape = { 8, 4, 4 };
        float[] g = SnacTestModel.Values(module + ".parametrizations.weight.original0", 8);
        float[] v = SnacTestModel.Values(module + ".parametrizations.weight.original1", 8 * 4 * 4);

        //Act
        ExportResult result = await store.ExportToOnnxAsync(SourceName,
            new ExportOptions { Route = ExportRoute.SnacDecoder }, null, TestContext.Current.CancellationToken);

        //Assert - worked out independently, in double precision, per input channel of the [in, out, k] weight.
        OnnxModel graph = await ReadGraphAsync(store, result.Name);
        OnnxTensorProto weight = graph.Graph.FindInitializer(module + ".weight");
        weight.Dimensions.Should().Equal(shape);
        float[] folded = Floats(weight);
        for (int row = 0; row < 8; row++)
        {
            double norm = Math.Sqrt(Enumerable.Range(row * 16, 16).Sum(i => (double)v[i] * v[i]));
            for (int i = row * 16; i < (row + 1) * 16; i++)
            {
                folded[i].Should().BeApproximately((float)(g[row] * v[i] / norm), 1e-6f);
            }
        }

        Floats(graph.Graph.FindInitializer(module + ".bias"))
            .Should().Equal(SnacTestModel.Values(module + ".bias", 4));
    }

    [Fact]
    public async Task ExportToOnnxAsync_with_SnacDecoder_writes_the_metadata_a_runner_reads()
    {
        //Arrange
        using var directory = new TempStoreDirectory();
        using var store = new ModelStore(CreateOptions(directory));
        await ImportAsync(store, directory, "model.safetensors");

        //Act
        ExportResult result = await store.ExportToOnnxAsync(SourceName,
            new ExportOptions { Route = ExportRoute.SnacDecoder }, null, TestContext.Current.CancellationToken);

        //Assert
        ResolvedModel derived = await store.ResolveAsync(result.Name, TestContext.Current.CancellationToken);
        string text = await File.ReadAllTextAsync(derived.Files.Single(file => file.Name == "snac_decoder.json").BlobPath,
            TestContext.Current.CancellationToken);
        using JsonDocument document = JsonDocument.Parse(text);
        JsonElement root = document.RootElement;
        root.GetProperty("format").GetString().Should().Be("codebrix.snac-decoder.v1");
        root.GetProperty("graph").GetString().Should().Be("snac_decoder.onnx");
        root.GetProperty("opset").GetInt32().Should().Be(17);
        root.GetProperty("sampling_rate").GetInt32().Should().Be(16);
        root.GetProperty("hop_length").GetInt32().Should().Be(4);
        root.GetProperty("codebook_size").GetInt32().Should().Be(5);
        root.GetProperty("vq_strides").EnumerateArray().Select(value => value.GetInt32()).Should().Equal(2, 1);
        root.GetProperty("latent_per_t0").GetInt32().Should().Be(2);
        root.GetProperty("noise_length_per_n").EnumerateArray().Select(value => value.GetInt32()).Should().Equal(2, 4);
        JsonElement[] inputs = root.GetProperty("inputs").EnumerateArray().ToArray();
        inputs.Select(input => input.GetProperty("name").GetString())
            .Should().Equal("codes_0", "codes_1", "noise_0", "noise_1");
        inputs[1].GetProperty("dims")[0].GetInt32().Should().Be(1);
        inputs[1].GetProperty("dims")[1].GetString().Should().Be("2*T0");
        inputs[3].GetProperty("dims")[2].GetString().Should().Be("8*T0");
        inputs[3].GetProperty("length_per_n").GetInt32().Should().Be(4);
        inputs[3].GetProperty("distribution").GetString().Should().Be("standard_normal");
        JsonElement output = root.GetProperty("outputs")[0];
        output.GetProperty("name").GetString().Should().Be("audio");
        output.GetProperty("length_per_n").GetInt32().Should().Be(4);
        JsonElement source = root.GetProperty("source");
        source.GetProperty("model").GetString().Should().Be(SourceName);
        source.GetProperty("revision").ValueKind.Should().Be(JsonValueKind.Null);
        source.GetProperty("checkpoint").GetString().Should().Be("model.safetensors");
        source.GetProperty("weight_norm").GetString().Should().Be("parametrizations");
        root.GetProperty("reference").GetProperty("commit").GetString()
            .Should().Be("8f79a718f1ad71f94f79999f0071348227aff22e");
    }

    [Fact]
    public async Task ExportToOnnxAsync_with_SnacDecoder_reads_a_pytorch_zip_written_by_torch_save()
    {
        //Arrange - the same weights in both containers must write the same graph, byte for byte.
        using var directory = new TempStoreDirectory();
        using var store = new ModelStore(CreateOptions(directory));
        await ImportAsync(store, directory, "model.safetensors");
        await ImportAsync(store, directory, "pytorch_model.bin", "local/test/snac-pickle:latest");

        //Act
        ExportResult fromSafetensors = await store.ExportToOnnxAsync(SourceName,
            new ExportOptions { Route = ExportRoute.SnacDecoder }, null, TestContext.Current.CancellationToken);
        ExportResult fromPickle = await store.ExportToOnnxAsync("local/test/snac-pickle:latest",
            new ExportOptions { Route = ExportRoute.SnacDecoder }, null, TestContext.Current.CancellationToken);

        //Assert
        ResolvedModel left = await store.ResolveAsync(fromSafetensors.Name, TestContext.Current.CancellationToken);
        ResolvedModel right = await store.ResolveAsync(fromPickle.Name, TestContext.Current.CancellationToken);
        right.Files.Single(file => file.Name == "snac_decoder.onnx").Digest
            .Should().Be(left.Files.Single(file => file.Name == "snac_decoder.onnx").Digest);
    }

    [Fact]
    public async Task ExportToOnnxAsync_with_SnacDecoder_reports_the_statuses_a_caller_can_show()
    {
        //Arrange
        using var directory = new TempStoreDirectory();
        using var store = new ModelStore(CreateOptions(directory));
        await ImportAsync(store, directory, "model.safetensors");
        var progress = new RecordingProgress();

        //Act
        await store.ExportToOnnxAsync(SourceName, new ExportOptions { Route = ExportRoute.SnacDecoder }, progress,
            TestContext.Current.CancellationToken);

        //Assert - nothing is materialized: the checkpoint is read straight out of its blob.
        progress.Statuses.Should().Equal("exporting", "collecting", "writing manifest", "success");
    }

    [Fact]
    public async Task ExportToOnnxAsync_with_SnacDecoder_records_the_provenance_a_managed_export_has()
    {
        //Arrange
        using var directory = new TempStoreDirectory();
        using var store = new ModelStore(CreateOptions(directory));
        await ImportAsync(store, directory, "model.safetensors");

        //Act
        ExportResult result = await store.ExportToOnnxAsync(SourceName,
            new ExportOptions { Route = ExportRoute.SnacDecoder }, null, TestContext.Current.CancellationToken);

        //Assert
        ModelInfo info = await store.ShowAsync(result.Name, TestContext.Current.CancellationToken);
        info.DerivedFrom.Should().Be(SourceName);
        info.Tool.Should().Be("CodeBrix.Ollama.ModelManager");
        info.ToolVersion.Should().Be(result.ToolVersion);
        info.Format.Should().Be("onnx");
        info.Settings["route"].Should().Be("SnacDecoder");
        info.Settings["requestedRoute"].Should().Be("SnacDecoder");
        info.Settings["precision"].Should().Be("fp32");
        info.Settings["sourceRevision"].Should().Be(string.Empty);
    }

    [Fact]
    public async Task ExportToOnnxAsync_with_SnacDecoder_refuses_another_precision_before_reading_anything()
    {
        //Arrange
        using var directory = new TempStoreDirectory();
        using var store = new ModelStore(CreateOptions(directory));
        await ImportAsync(store, directory, "model.safetensors");

        //Act
        Func<Task> act = () => store.ExportToOnnxAsync(SourceName,
            new ExportOptions { Route = ExportRoute.SnacDecoder, Precision = "int8" }, null,
            TestContext.Current.CancellationToken);

        //Assert
        (await act.Should().ThrowAsync<ArgumentException>()).Which.Message.Should().Contain("FP32 only");
        (await store.ExistsAsync("local/test/snac:onnx", TestContext.Current.CancellationToken)).Should().BeFalse();
    }

    [Fact]
    public async Task ExportToOnnxAsync_with_SnacDecoder_refuses_a_model_with_a_local_attention_layer()
    {
        //Arrange
        using var directory = new TempStoreDirectory();
        using var store = new ModelStore(CreateOptions(directory));
        await ImportAsync(store, directory, "model.safetensors",
            config: SnacTestModel.TinyConfigJson.Replace("\"attn_window_size\": null", "\"attn_window_size\": 4",
                StringComparison.Ordinal));

        //Act
        Func<Task> act = () => store.ExportToOnnxAsync(SourceName,
            new ExportOptions { Route = ExportRoute.SnacDecoder }, null, TestContext.Current.CancellationToken);

        //Assert
        (await act.Should().ThrowAsync<NotSupportedException>()).Which.Message.Should().Contain("attn_window_size");
    }

    [Fact]
    public async Task ExportToOnnxAsync_with_SnacDecoder_refuses_a_bundle_with_no_weights()
    {
        //Arrange
        using var directory = new TempStoreDirectory();
        using var store = new ModelStore(CreateOptions(directory));
        await ImportAsync(store, directory, null);

        //Act
        Func<Task> act = () => store.ExportToOnnxAsync(SourceName,
            new ExportOptions { Route = ExportRoute.SnacDecoder }, null, TestContext.Current.CancellationToken);

        //Assert
        (await act.Should().ThrowAsync<CheckpointFormatException>()).Which.Message.Should().Contain("holds neither");
    }

    [Fact]
    public async Task ExportToOnnxAsync_with_SnacDecoder_refuses_a_checkpoint_of_another_model()
    {
        //Arrange - the 24 kHz configuration over the tiny model's weights.
        using var directory = new TempStoreDirectory();
        using var store = new ModelStore(CreateOptions(directory));
        await ImportAsync(store, directory, "model.safetensors", config: SnacTestModel.Snac24kHzConfigJson);

        //Act
        Func<Task> act = () => store.ExportToOnnxAsync(SourceName,
            new ExportOptions { Route = ExportRoute.SnacDecoder }, null, TestContext.Current.CancellationToken);

        //Assert
        await act.Should().ThrowAsync<CheckpointFormatException>();
        (await store.ExistsAsync("local/test/snac:onnx", TestContext.Current.CancellationToken)).Should().BeFalse();
    }

    [Fact]
    public async Task OpenAsync_reads_the_tensors_of_a_pytorch_zip_whose_state_dictionary_carries_metadata()
    {
        //Arrange
        using var directory = new TempStoreDirectory();
        string path = Path.Combine(directory.DirectoryPath, "pytorch_model.bin");
        List<KeyValuePair<string, long[]>> inventory = SnacTestModel.CheckpointInventory(SnacTestModel.Tiny(), false);
        SnacTestModel.WritePyTorchZip(path, inventory, withMetadata: true);

        //Act
        using PyTorchZipReader reader = await PyTorchZipReader.OpenAsync(path, TestContext.Current.CancellationToken);

        //Assert
        reader.Tensors.Select(tensor => tensor.Name).Should().Equal(inventory.Select(entry => entry.Key));
        reader.Tensors.Should().NotContain(tensor => tensor.Name == "_metadata");
    }

    [Fact]
    public void ChooseRoute_never_takes_the_SnacDecoder_route_by_itself()
        => OnnxExport.ChooseRoute(Files("config.json", "pytorch_model.bin"), SnacTestModel.Snac24kHzConfigJson)
            .Should().Be(ExportRoute.Optimum);

    [Fact]
    public void The_SnacDecoder_route_needs_no_Python_and_records_this_library_as_its_tool()
    {
        //Assert
        OnnxExport.ModulesFor(ExportRoute.SnacDecoder).Should().BeEmpty();
        OnnxExport.ToolFor(ExportRoute.SnacDecoder).Should().Be("CodeBrix.Ollama.ModelManager");
        OnnxExport.IsManaged(ExportRoute.SnacDecoder).Should().BeTrue();
        OnnxExport.IsMuseCoco(ExportRoute.SnacDecoder).Should().BeFalse();
        OnnxExport.SavesChatTemplates(ExportRoute.SnacDecoder).Should().BeFalse();
        OnnxExport.FloorsWaivedBy(ExportRoute.SnacDecoder, new ExportOptions { AllowUnpatchedTransformers = true })
            .Should().BeEmpty();
    }

    private static ModelStoreOptions CreateOptions(TempStoreDirectory directory)
        => new ModelStoreOptions
        {
            StoreDirectory = Path.Combine(directory.DirectoryPath, "store"),
            DefaultRegistryHost = "registry.test"
        };

    /// <summary>
    /// Imports a folder shaped like the publisher's repository: <c>config.json</c>, a README and, unless
    /// <paramref name="checkpoint"/> is <see langword="null"/>, the tiny model's weights under that file name.
    /// </summary>
    private static async Task ImportAsync(ModelStore store, TempStoreDirectory directory, string checkpoint,
        string name = SourceName, string config = SnacTestModel.TinyConfigJson)
    {
        string root = Path.Combine(directory.DirectoryPath, "source-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(root);
        await File.WriteAllTextAsync(Path.Combine(root, "config.json"), config, TestContext.Current.CancellationToken);
        await File.WriteAllTextAsync(Path.Combine(root, "README.md"), "# tiny snac\n",
            TestContext.Current.CancellationToken);

        List<KeyValuePair<string, long[]>> inventory = SnacTestModel.CheckpointInventory(SnacTestModel.Tiny(), false);
        if (checkpoint == "model.safetensors")
        {
            SnacTestModel.WriteSafetensors(Path.Combine(root, checkpoint), inventory);
        }
        else if (checkpoint != null)
        {
            SnacTestModel.WritePyTorchZip(Path.Combine(root, checkpoint), inventory, withMetadata: true);
        }

        await store.ImportBundleAsync(name, root, cancellationToken: TestContext.Current.CancellationToken);
    }

    private static async Task<OnnxModel> ReadGraphAsync(ModelStore store, string name)
    {
        ResolvedModel derived = await store.ResolveAsync(name, TestContext.Current.CancellationToken);
        return await OnnxModel.ReadAsync(derived.Files.Single(file => file.Name == "snac_decoder.onnx").BlobPath,
            TestContext.Current.CancellationToken);
    }

    private static float[] Floats(OnnxTensorProto tensor)
    {
        var values = new float[tensor.RawData.Length / sizeof(float)];
        for (int i = 0; i < values.Length; i++)
        {
            values[i] = BinaryPrimitives.ReadSingleLittleEndian(tensor.RawData.AsSpan(i * sizeof(float)));
        }

        return values;
    }

    private static IReadOnlyList<ResolvedFile> Files(params string[] names)
        => names.Select(name => new ResolvedFile(name, "/blobs/" + name, 1, "sha256:" + new string('0', 64))).ToList();
}
