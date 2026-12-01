using System;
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
/// Covers the <see cref="ExportRoute.VoxCpm2"/> route end to end on a tiny synthetic VoxCPM2, with no Python
/// anywhere: a bundle shaped like the publisher's repository imported into a store, exported at both precisions,
/// and the derived bundle read back - the seven graphs and their side files, the weights inside them,
/// <c>voxcpm2.json</c>, the copied tokenizer files and the provenance - and every refusal the route makes before it
/// writes anything.
/// </summary>
public sealed class VoxCpm2ExportTests
{
    private const string SourceName = "local/test/voxcpm2:latest";

    /// <summary>
    /// What the tiny model's export writes. Its audio VAE decoder has no weight of a kilobyte or more, so that graph
    /// keeps every weight inside itself and has no side file; the published decoder has one.
    /// </summary>
    private static readonly string[] ExpectedFiles =
    {
        "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json", "voxcpm2.json",
        "voxcpm2_audio_vae_decoder.onnx", "voxcpm2_base_lm.onnx",
        "voxcpm2_base_lm.onnx.data", "voxcpm2_heads.onnx", "voxcpm2_heads.onnx.data", "voxcpm2_local_dit.onnx",
        "voxcpm2_local_dit.onnx.data", "voxcpm2_local_encoder.onnx", "voxcpm2_local_encoder.onnx.data",
        "voxcpm2_residual_lm.onnx", "voxcpm2_residual_lm.onnx.data", "voxcpm2_text_embedding.onnx",
        "voxcpm2_text_embedding.onnx.data"
    };

    [Fact]
    public async Task ExportToOnnxAsync_with_VoxCpm2_writes_seven_graphs_their_side_files_the_metadata_and_the_tokenizer()
    {
        //Arrange
        using var directory = new TempStoreDirectory();
        using var store = new ModelStore(CreateOptions(directory));
        await ImportAsync(store, directory);

        //Act
        ExportResult result = await store.ExportToOnnxAsync(SourceName,
            new ExportOptions { Route = ExportRoute.VoxCpm2, Precision = "int8" }, null,
            TestContext.Current.CancellationToken);

        //Assert
        result.Name.Should().Be("local/test/voxcpm2:onnx");
        result.RouteUsed.Should().Be(ExportRoute.VoxCpm2);
        result.Tool.Should().Be("CodeBrix.Ollama.ModelManager");
        result.ToolVersion.Should().Be(typeof(ModelStore).Assembly.GetName().Version.ToString());
        result.Files.OrderBy(file => file, StringComparer.Ordinal).Should().Equal(ExpectedFiles);
        result.Files.Should().NotContain("tokenization_voxcpm2.py");
        result.Files.Should().NotContain("config.json");
    }

    [Fact]
    public async Task ExportToOnnxAsync_with_VoxCpm2_writes_graphs_whose_side_files_hold_every_large_weight()
    {
        //Arrange
        using var directory = new TempStoreDirectory();
        using var store = new ModelStore(CreateOptions(directory));
        await ImportAsync(store, directory);

        //Act
        ExportResult result = await store.ExportToOnnxAsync(SourceName,
            new ExportOptions { Route = ExportRoute.VoxCpm2, Precision = "int8" }, null,
            TestContext.Current.CancellationToken);

        //Assert - each graph, its side file laid beside it, reads back and is well formed.
        ResolvedModel derived = await store.ResolveAsync(result.Name, TestContext.Current.CancellationToken);
        foreach (string graphFile in ExpectedFiles.Where(file => file.EndsWith(".onnx", StringComparison.Ordinal)))
        {
            OnnxModel graph = await ReadGraphAsync(derived, graphFile, directory);
            graph.Graph.Initializers.Where(tensor => tensor.HasExternalData)
                .Should().OnlyContain(tensor => tensor.GetExternalDataValue("location") == graphFile + ".data");
            await graph.LoadExternalDataAsync(TestContext.Current.CancellationToken);
            VoxCpm2GraphBuilderTests.RequireWellFormed(graph.Proto);
            graph.Proto.ProducerVersion.Should().Be(result.ToolVersion);
        }

        ResolvedFile onnx = derived.Files.Single(file => file.Name == "voxcpm2_base_lm.onnx");
        onnx.Size.Should().BeLessThan(64 * 1024, "the graph file holds the structure, the side file the weights");
    }

    [Fact]
    public async Task ExportToOnnxAsync_with_VoxCpm2_writes_the_same_graphs_the_builders_write_from_the_bfloat16_weights()
    {
        //Arrange
        using var directory = new TempStoreDirectory();
        using var store = new ModelStore(CreateOptions(directory));
        await ImportAsync(store, directory);
        OnnxModelProto expected = await VoxCpm2GraphBuilderTests.BuildAsync("local_dit", VoxCpm2LinearFormat.Int8);

        //Act
        ExportResult result = await store.ExportToOnnxAsync(SourceName,
            new ExportOptions { Route = ExportRoute.VoxCpm2, Precision = "int8" }, null,
            TestContext.Current.CancellationToken);

        //Assert - every initializer of the exported graph holds the bytes the in-memory build holds.
        ResolvedModel derived = await store.ResolveAsync(result.Name, TestContext.Current.CancellationToken);
        OnnxModel graph = await ReadGraphAsync(derived, "voxcpm2_local_dit.onnx", directory);
        await graph.LoadExternalDataAsync(TestContext.Current.CancellationToken);
        graph.Graph.Initializers.Select(tensor => tensor.Name)
            .Should().Equal(expected.Graph.Initializers.Select(tensor => tensor.Name));
        foreach (OnnxTensorProto tensor in graph.Graph.Initializers)
        {
            tensor.RawData.Should().Equal(expected.Graph.FindInitializer(tensor.Name).RawData, tensor.Name);
        }

        graph.Graph.Nodes.Select(node => node.Name).Should().Equal(expected.Graph.Nodes.Select(node => node.Name));
    }

    [Fact]
    public async Task ExportToOnnxAsync_with_VoxCpm2_at_fp32_keeps_every_weight_single_precision()
    {
        //Arrange
        using var directory = new TempStoreDirectory();
        using var store = new ModelStore(CreateOptions(directory));
        await ImportAsync(store, directory);

        //Act
        ExportResult result = await store.ExportToOnnxAsync(SourceName,
            new ExportOptions { Route = ExportRoute.VoxCpm2, OutputName = "local/test/voxcpm2:onnx-fp32" }, null,
            TestContext.Current.CancellationToken);

        //Assert
        ResolvedModel derived = await store.ResolveAsync(result.Name, TestContext.Current.CancellationToken);
        OnnxModel graph = await ReadGraphAsync(derived, "voxcpm2_base_lm.onnx", directory);
        graph.Graph.Nodes.Should().NotContain(node => node.OpType == "MatMulNBits");
        graph.Graph.Initializers.Should().OnlyContain(tensor => tensor.DataType == (int)OnnxTensorDataType.Float
            || tensor.DataType == (int)OnnxTensorDataType.Int64);
        using JsonDocument metadata = await ReadMetadataAsync(store, result.Name);
        metadata.RootElement.GetProperty("precision").GetString().Should().Be("fp32");
        metadata.RootElement.GetProperty("linear_weights").GetProperty("operator").GetString().Should().Be("MatMul");
    }

    [Fact]
    public async Task ExportToOnnxAsync_with_VoxCpm2_copies_the_tokenizer_files_byte_for_byte()
    {
        //Arrange
        using var directory = new TempStoreDirectory();
        using var store = new ModelStore(CreateOptions(directory));
        await ImportAsync(store, directory);

        //Act
        ExportResult result = await store.ExportToOnnxAsync(SourceName,
            new ExportOptions { Route = ExportRoute.VoxCpm2, Precision = "int8" }, null,
            TestContext.Current.CancellationToken);

        //Assert
        ResolvedModel derived = await store.ResolveAsync(result.Name, TestContext.Current.CancellationToken);
        foreach (KeyValuePair<string, string> file in VoxCpm2TestModel.TokenizerFiles)
        {
            string text = await File.ReadAllTextAsync(derived.Files.Single(candidate => candidate.Name == file.Key)
                .BlobPath, TestContext.Current.CancellationToken);
            text.Should().Be(file.Value);
        }
    }

    [Fact]
    public async Task ExportToOnnxAsync_with_VoxCpm2_writes_the_metadata_a_runner_reads()
    {
        //Arrange
        using var directory = new TempStoreDirectory();
        using var store = new ModelStore(CreateOptions(directory));
        await ImportAsync(store, directory);

        //Act
        ExportResult result = await store.ExportToOnnxAsync(SourceName,
            new ExportOptions { Route = ExportRoute.VoxCpm2, Precision = "int8" }, null,
            TestContext.Current.CancellationToken);

        //Assert
        using JsonDocument document = await ReadMetadataAsync(store, result.Name);
        JsonElement root = document.RootElement;
        root.GetProperty("format").GetString().Should().Be("codebrix.voxcpm2.v1");
        root.GetProperty("opset").GetInt32().Should().Be(17);
        root.GetProperty("precision").GetString().Should().Be("int8");
        JsonElement linear = root.GetProperty("linear_weights");
        linear.GetProperty("operator").GetString().Should().Be("MatMulNBits");
        linear.GetProperty("bits").GetInt32().Should().Be(8);
        linear.GetProperty("block_size").GetInt32().Should().Be(32);
        linear.GetProperty("zero_point").GetInt32().Should().Be(128);

        JsonElement model = root.GetProperty("model");
        model.GetProperty("patch_size").GetInt32().Should().Be(2);
        model.GetProperty("audio_start_token").GetInt32().Should().Be(101);
        model.GetProperty("max_length").GetInt32().Should().Be(32);
        model.GetProperty("stacks").GetProperty("base_lm").GetProperty("num_layers").GetInt32().Should().Be(2);
        model.GetProperty("stacks").GetProperty("residual_lm").GetProperty("rope").GetBoolean().Should().BeFalse();
        model.GetProperty("stacks").GetProperty("local_dit").GetProperty("rope_positions").GetInt32().Should().Be(7);

        JsonElement[] graphs = root.GetProperty("graphs").EnumerateArray().ToArray();
        graphs.Select(graph => graph.GetProperty("role").GetString()).Should().Equal("text_embedding", "base_lm",
            "residual_lm", "local_encoder", "local_dit", "heads", "audio_vae_decoder");
        JsonElement baseLm = graphs[1];
        baseLm.GetProperty("file").GetString().Should().Be("voxcpm2_base_lm.onnx");
        baseLm.GetProperty("data").GetString().Should().Be("voxcpm2_base_lm.onnx.data");
        baseLm.GetProperty("operators").EnumerateArray().Select(op => op.GetString()).Should().Contain(
            "com.microsoft:GroupQueryAttention", "com.microsoft:MatMulNBits", "SimplifiedLayerNormalization");
        JsonElement past = baseLm.GetProperty("inputs")[1];
        past.GetProperty("name").GetString().Should().Be("past_key_values.0.key");
        past.GetProperty("type").GetString().Should().Be("float32");
        past.GetProperty("dims").EnumerateArray().Select(dim => dim.ToString())
            .Should().Equal("1", "2", "past_sequence_length", "16");
        graphs[6].GetProperty("outputs")[0].GetProperty("dims")[2].GetString().Should().Be("6*latent_frames");
        graphs[6].GetProperty("data").ValueKind.Should().Be(JsonValueKind.Null);

        root.GetProperty("kv_cache").GetProperty("graphs").GetProperty("voxcpm2_base_lm.onnx").GetInt32().Should().Be(2);
        JsonElement audio = root.GetProperty("audio");
        audio.GetProperty("sample_rate").GetInt32().Should().Be(48000);
        audio.GetProperty("samples_per_latent_frame").GetInt32().Should().Be(6);
        audio.GetProperty("samples_per_patch").GetInt32().Should().Be(12);
        audio.GetProperty("sr_condition_bucket").GetInt32().Should().Be(3);
        JsonElement generation = root.GetProperty("generation");
        generation.GetProperty("inference_timesteps").GetInt32().Should().Be(10);
        generation.GetProperty("cfg_value").GetDouble().Should().Be(2.0);
        generation.GetProperty("min_len").GetInt32().Should().Be(2);
        generation.GetProperty("noise_shape").EnumerateArray().Select(dim => dim.GetInt32()).Should().Equal(1, 8, 2);
        JsonElement tokenizer = root.GetProperty("tokenizer");
        tokenizer.GetProperty("add_special_tokens").GetBoolean().Should().BeFalse();
        tokenizer.GetProperty("append_token_ids").EnumerateArray().Select(id => id.GetInt32()).Should().Equal(101);
        tokenizer.GetProperty("files").EnumerateArray().Select(file => file.GetString())
            .Should().Equal("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json");
        JsonElement source = root.GetProperty("source");
        source.GetProperty("model").GetString().Should().Be(SourceName);
        source.GetProperty("revision").ValueKind.Should().Be(JsonValueKind.Null);
        source.GetProperty("model_dtype").GetString().Should().Be("BF16");
        source.GetProperty("audio_vae_weight_norm").GetString().Should().Be("weight_g/weight_v");
        source.GetProperty("audio_vae_tensors_skipped").GetInt32().Should().Be(VoxCpm2TestModel.AudioVaeInventory()
            .Count(entry => entry.Key.StartsWith("encoder.", StringComparison.Ordinal)));
        root.GetProperty("reference").GetProperty("commit").GetString()
            .Should().Be("300e4260b509066151d623dc9c0aa922cf82232b");
    }

    [Fact]
    public async Task ExportToOnnxAsync_with_VoxCpm2_reports_each_file_it_writes()
    {
        //Arrange
        using var directory = new TempStoreDirectory();
        using var store = new ModelStore(CreateOptions(directory));
        await ImportAsync(store, directory);
        var progress = new RecordingProgress();

        //Act
        await store.ExportToOnnxAsync(SourceName, new ExportOptions { Route = ExportRoute.VoxCpm2, Precision = "int8" },
            progress, TestContext.Current.CancellationToken);

        //Assert - nothing is materialized: both checkpoints are read straight out of their blobs.
        progress.Statuses.Should().Equal("exporting", "exporting voxcpm2_text_embedding.onnx",
            "exporting voxcpm2_base_lm.onnx", "exporting voxcpm2_residual_lm.onnx",
            "exporting voxcpm2_local_encoder.onnx", "exporting voxcpm2_local_dit.onnx", "exporting voxcpm2_heads.onnx",
            "exporting voxcpm2_audio_vae_decoder.onnx", "exporting tokenizer.json", "exporting tokenizer_config.json",
            "exporting special_tokens_map.json", "collecting", "writing manifest", "success");
    }

    [Fact]
    public async Task ExportToOnnxAsync_with_VoxCpm2_records_the_provenance_a_managed_export_has()
    {
        //Arrange
        using var directory = new TempStoreDirectory();
        using var store = new ModelStore(CreateOptions(directory));
        await ImportAsync(store, directory);

        //Act
        ExportResult result = await store.ExportToOnnxAsync(SourceName,
            new ExportOptions { Route = ExportRoute.VoxCpm2, Precision = "int8" }, null,
            TestContext.Current.CancellationToken);

        //Assert
        ModelInfo info = await store.ShowAsync(result.Name, TestContext.Current.CancellationToken);
        info.DerivedFrom.Should().Be(SourceName);
        info.Tool.Should().Be("CodeBrix.Ollama.ModelManager");
        info.Format.Should().Be("onnx");
        info.Settings["route"].Should().Be("VoxCpm2");
        info.Settings["precision"].Should().Be("int8");
        info.Settings["linearWeights"].Should().Be("MatMulNBits-8bit-block32-symmetric");
        info.Settings["sourceRevision"].Should().Be(string.Empty);
    }

    [Fact]
    public async Task ExportToOnnxAsync_with_VoxCpm2_refuses_another_precision_before_reading_anything()
    {
        //Arrange
        using var directory = new TempStoreDirectory();
        using var store = new ModelStore(CreateOptions(directory));
        await ImportAsync(store, directory);

        //Act
        Func<Task> act = () => store.ExportToOnnxAsync(SourceName,
            new ExportOptions { Route = ExportRoute.VoxCpm2, Precision = "int4" }, null,
            TestContext.Current.CancellationToken);

        //Assert
        (await act.Should().ThrowAsync<ArgumentException>()).Which.Message.Should().Contain("\"int8\"");
        (await store.ExistsAsync("local/test/voxcpm2:onnx", TestContext.Current.CancellationToken)).Should().BeFalse();
    }

    [Theory]
    [InlineData("audiovae.pth")]
    [InlineData("model.safetensors")]
    [InlineData("tokenizer.json")]
    [InlineData("special_tokens_map.json")]
    public async Task ExportToOnnxAsync_with_VoxCpm2_refuses_a_bundle_missing_a_file_it_needs(string missing)
    {
        //Arrange
        using var directory = new TempStoreDirectory();
        using var store = new ModelStore(CreateOptions(directory));
        await ImportAsync(store, directory, without: missing);

        //Act
        Func<Task> act = () => store.ExportToOnnxAsync(SourceName,
            new ExportOptions { Route = ExportRoute.VoxCpm2, Precision = "int8" }, null,
            TestContext.Current.CancellationToken);

        //Assert
        (await act.Should().ThrowAsync<CheckpointFormatException>()).Which.Message.Should().Contain(missing);
    }

    [Fact]
    public async Task ExportToOnnxAsync_with_VoxCpm2_refuses_a_checkpoint_of_another_model_before_writing_anything()
    {
        //Arrange - a configuration with three text layers over the tiny model's two.
        using var directory = new TempStoreDirectory();
        using var store = new ModelStore(CreateOptions(directory));
        await ImportAsync(store, directory, config: VoxCpm2TestModel.TinyConfigJson().Replace(
            "\"num_hidden_layers\": 2", "\"num_hidden_layers\": 3", StringComparison.Ordinal));

        //Act
        Func<Task> act = () => store.ExportToOnnxAsync(SourceName,
            new ExportOptions { Route = ExportRoute.VoxCpm2, Precision = "int8" }, null,
            TestContext.Current.CancellationToken);

        //Assert
        (await act.Should().ThrowAsync<CheckpointFormatException>()).Which.Message.Should().Contain("base_lm.layers.2");
        (await store.ExistsAsync("local/test/voxcpm2:onnx", TestContext.Current.CancellationToken)).Should().BeFalse();
    }

    [Fact]
    public async Task ExportToOnnxAsync_with_VoxCpm2_refuses_a_model_that_is_not_voxcpm2()
    {
        //Arrange
        using var directory = new TempStoreDirectory();
        using var store = new ModelStore(CreateOptions(directory));
        await ImportAsync(store, directory, config: VoxCpm2TestModel.TinyConfigJson().Replace(
            "\"architecture\": \"voxcpm2\"", "\"architecture\": \"voxcpm\"", StringComparison.Ordinal));

        //Act
        Func<Task> act = () => store.ExportToOnnxAsync(SourceName,
            new ExportOptions { Route = ExportRoute.VoxCpm2, Precision = "int8" }, null,
            TestContext.Current.CancellationToken);

        //Assert
        (await act.Should().ThrowAsync<CheckpointFormatException>()).Which.Message.Should().Contain("voxcpm2");
    }

    [Fact]
    public void ChooseRoute_never_takes_the_VoxCpm2_route_by_itself()
        => OnnxExport.ChooseRoute(Files("config.json", "model.safetensors", "audiovae.pth"),
                VoxCpm2TestModel.PublishedConfigJson)
            .Should().Be(ExportRoute.Optimum);

    [Fact]
    public void The_VoxCpm2_route_needs_no_Python_and_records_this_library_as_its_tool()
    {
        //Assert
        OnnxExport.ModulesFor(ExportRoute.VoxCpm2).Should().BeEmpty();
        OnnxExport.ToolFor(ExportRoute.VoxCpm2).Should().Be("CodeBrix.Ollama.ModelManager");
        OnnxExport.IsManaged(ExportRoute.VoxCpm2).Should().BeTrue();
        OnnxExport.IsMuseCoco(ExportRoute.VoxCpm2).Should().BeFalse();
        OnnxExport.SavesChatTemplates(ExportRoute.VoxCpm2).Should().BeFalse();
        OnnxExport.FloorsWaivedBy(ExportRoute.VoxCpm2, new ExportOptions { AllowUnpatchedTransformers = true })
            .Should().BeEmpty();
        VoxCpm2Export.RequirePrecision(new ExportOptions()).Should().Be(VoxCpm2LinearFormat.Float32);
        VoxCpm2Export.RequirePrecision(new ExportOptions { Precision = "INT8" }).Should().Be(VoxCpm2LinearFormat.Int8);
    }

    private static ModelStoreOptions CreateOptions(TempStoreDirectory directory)
        => new ModelStoreOptions
        {
            StoreDirectory = Path.Combine(directory.DirectoryPath, "store"),
            DefaultRegistryHost = "registry.test"
        };

    private static async Task ImportAsync(ModelStore store, TempStoreDirectory directory, string config = null,
        string without = null)
    {
        string root = Path.Combine(directory.DirectoryPath, "source-" + Guid.NewGuid().ToString("N"));
        VoxCpm2TestModel.WriteRepository(root, config);
        if (without != null)
        {
            File.Delete(Path.Combine(root, without));
        }

        await store.ImportBundleAsync(SourceName, root, cancellationToken: TestContext.Current.CancellationToken);
    }

    /// <summary>
    /// Reads one graph with its side file beside it, the way a runner lays a bundle out: both blobs are linked into
    /// one folder under their bundle names.
    /// </summary>
    private static async Task<OnnxModel> ReadGraphAsync(ResolvedModel derived, string graphFile,
        TempStoreDirectory directory)
    {
        string folder = Path.Combine(directory.DirectoryPath, "graphs-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(folder);
        foreach (ResolvedFile file in derived.Files.Where(file => file.Name.StartsWith(graphFile, StringComparison.Ordinal)))
        {
            File.Copy(file.BlobPath, Path.Combine(folder, file.Name));
        }

        return await OnnxModel.ReadAsync(Path.Combine(folder, graphFile), TestContext.Current.CancellationToken);
    }

    private static async Task<JsonDocument> ReadMetadataAsync(ModelStore store, string name)
    {
        ResolvedModel derived = await store.ResolveAsync(name, TestContext.Current.CancellationToken);
        string text = await File.ReadAllTextAsync(derived.Files.Single(file => file.Name == "voxcpm2.json").BlobPath,
            TestContext.Current.CancellationToken);
        return JsonDocument.Parse(text);
    }

    private static IReadOnlyList<ResolvedFile> Files(params string[] names)
        => names.Select(name => new ResolvedFile(name, "/blobs/" + name, 1, "sha256:" + new string('0', 64))).ToList();
}
