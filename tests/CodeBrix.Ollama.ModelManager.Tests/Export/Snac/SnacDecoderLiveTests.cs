using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Threading.Tasks;
using CodeBrix.Ollama.Core;
using SilverAssertions;
using Xunit;

namespace CodeBrix.Ollama.ModelManager.Tests;

/// <summary>
/// The test that exports the publisher's own SNAC 24 kHz checkpoint: hubertsiuzdak/snac_24khz, pulled at a
/// pinned commit into a store this machine keeps, read tensor by tensor, and exported with the managed
/// <see cref="ExportRoute.SnacDecoder"/> route into the derived bundle <c>hf.co/hubertsiuzdak/snac_24khz:onnx</c>
/// beside it. Nothing is removed afterwards: the store is the one a runner reads the decoder from.
/// </summary>
/// <remarks>
/// <para>
/// Two gates, both test-side: <see cref="MusicModelDefinitions.LiveTestsGate"/> and <see cref="SnacTestsGate"/>
/// must both be "1", and <see cref="StoreVariable"/> must name the store directory. The pull is about 80 MB and
/// costs nothing when the commit is already in the store. The export writes its graph into the system temporary
/// directory before it is stored, so point TMPDIR at the store's own volume when that matters.
/// </para>
/// <para>
/// The tensor inventory, the operator histogram and the graph's size are written to the test output.
/// </para>
/// </remarks>
public sealed class SnacDecoderLiveTests
{
    /// <summary>The gate this test needs beside the live-test gate.</summary>
    public const string SnacTestsGate = "CODEBRIX_OLLAMA_RUN_SNAC_TESTS";

    /// <summary>The variable naming the store directory the model is pulled into and exported in.</summary>
    public const string StoreVariable = "CODEBRIX_OLLAMA_SNAC_STORE";

    /// <summary>The model, by the name a bundle pull of the Hugging Face repository stores it under.</summary>
    public const string ModelName = "hf.co/hubertsiuzdak/snac_24khz";

    /// <summary>The publisher's repository.</summary>
    public const string Repository = "hubertsiuzdak/snac_24khz";

    /// <summary>The commit the repository's main branch resolved to on 2026-11-30.</summary>
    public const string PinnedRevision = "d73ad176a12188fcf4f360ba3bf2c2fbbe8f58ec";

    private readonly ITestOutputHelper output;

    /// <summary>Creates the test class with the output the inventory and the histogram are written to.</summary>
    /// <param name="output">Where the report goes.</param>
    public SnacDecoderLiveTests(ITestOutputHelper output)
    {
        this.output = output;
    }

    [EnvGatedFact(new[] { MusicModelDefinitions.LiveTestsGate, SnacTestsGate })]
    public async Task The_published_24kHz_checkpoint_exports_to_the_decoder_graph_the_contract_describes()
    {
        //Arrange
        string storeDirectory = Environment.GetEnvironmentVariable(StoreVariable);
        if (string.IsNullOrWhiteSpace(storeDirectory))
        {
            throw new InvalidOperationException("Set " + StoreVariable + " to the store directory to run this test.");
        }

        using var store = new ModelStore(new ModelStoreOptions { StoreDirectory = storeDirectory });
        await foreach (PullProgress _ in store.PullAsync(ModelName,
            PullOptions.ForHuggingFace(Repository, PinnedRevision, FileFilter.Default),
            TestContext.Current.CancellationToken))
        {
        }

        ModelInfo source = await store.ShowAsync(ModelName, TestContext.Current.CancellationToken);
        source.Config.AdditionalProperties[ModelConfigKeys.Revision].GetString().Should().Be(PinnedRevision);
        ResolvedModel resolved = await store.ResolveAsync(ModelName, TestContext.Current.CancellationToken);
        ResolvedFile checkpoint = resolved.Files.Single(file => file.Name == "pytorch_model.bin");
        string configJson = await File.ReadAllTextAsync(resolved.Files.Single(file => file.Name == "config.json")
            .BlobPath, TestContext.Current.CancellationToken);
        var layout = new SnacDecoderLayout(SnacDecoderConfig.Parse(configJson, ModelName + "/config.json"));

        //Act - the inventory, read the way the route reads it.
        SnacCheckpointPlan plan;
        using (PyTorchZipReader reader = await PyTorchZipReader.OpenAsync(checkpoint.BlobPath,
                   TestContext.Current.CancellationToken))
        {
            plan = SnacCheckpointPlan.Create(reader.Tensors, layout, ModelName);
            output.WriteLine("pytorch_model.bin: zip pickle, archive prefix " + reader.ArchivePrefix + ", " +
                reader.Tensors.Count + " tensors, weight norm named " + plan.WeightNormNaming);
            var consumed = new HashSet<string>(plan.Consumed, StringComparer.Ordinal);
            foreach (CheckpointTensor tensor in reader.Tensors)
            {
                output.WriteLine((consumed.Contains(tensor.Name) ? "read    " : "skipped ") + tensor.DataType + " " +
                    SnacTensor.Describe(tensor.Shape) + " " + tensor.Name);
            }

            reader.Tensors.Should().OnlyContain(tensor => tensor.DataType == CheckpointDataType.F32);
            (plan.Consumed.Count + plan.Skipped.Count).Should().Be(reader.Tensors.Count);
        }

        //Act - the export.
        ExportResult result = await store.ExportToOnnxAsync(ModelName,
            new ExportOptions { Route = ExportRoute.SnacDecoder, Overwrite = true }, null,
            TestContext.Current.CancellationToken);

        //Assert
        plan.WeightNormNaming.Should().Be("parametrizations");
        plan.Consumed.Should().HaveCount(142);
        plan.Skipped.Should().HaveCount(127);
        result.Name.Should().Be(ModelName + ":onnx");
        result.Files.Should().Equal("snac_decoder.json", "snac_decoder.onnx");

        ResolvedModel derived = await store.ResolveAsync(result.Name, TestContext.Current.CancellationToken);
        ResolvedFile graphFile = derived.Files.Single(file => file.Name == "snac_decoder.onnx");
        OnnxModel graph = await OnnxModel.ReadAsync(graphFile.BlobPath, TestContext.Current.CancellationToken);
        Dictionary<string, int> histogram = graph.Graph.Nodes.GroupBy(node => node.OpType)
            .ToDictionary(group => group.Key, group => group.Count(), StringComparer.Ordinal);
        output.WriteLine("derived bundle " + result.Name + ": " + string.Join(", ", result.Files));
        output.WriteLine("snac_decoder.onnx: " + graphFile.Size.ToString(CultureInfo.InvariantCulture) + " bytes, " +
            graph.Graph.Nodes.Count + " nodes, " + graph.Graph.Initializers.Count + " initializers, digest " +
            graphFile.Digest);
        output.WriteLine("operators: " + string.Join(", ", histogram.OrderBy(pair => pair.Key, StringComparer.Ordinal)
            .Select(pair => pair.Key + " " + pair.Value)));

        histogram.Should().BeEquivalentTo(new Dictionary<string, int>(StringComparer.Ordinal)
        {
            ["Gather"] = 3, ["Transpose"] = 3, ["Unsqueeze"] = 2, ["Expand"] = 2, ["Reshape"] = 2, ["Conv"] = 34,
            ["ConvTranspose"] = 4, ["Mul"] = 91, ["Sin"] = 29, ["Add"] = 47, ["Tanh"] = 1
        });
        graph.Proto.OpsetImports.Should().ContainSingle(opset => opset.Version == 17 && string.IsNullOrEmpty(opset.Domain));
        graph.Graph.Initializers.Should().OnlyContain(tensor => !tensor.HasExternalData
            && tensor.DataType != (int)OnnxTensorDataType.Float16);
        var read = new HashSet<string>(graph.Graph.Nodes.SelectMany(node => node.Inputs), StringComparer.Ordinal);
        graph.Graph.Initializers.Should().OnlyContain(tensor => read.Contains(tensor.Name));

        string metadata = await File.ReadAllTextAsync(derived.Files.Single(file => file.Name == "snac_decoder.json")
            .BlobPath, TestContext.Current.CancellationToken);
        using JsonDocument document = JsonDocument.Parse(metadata);
        document.RootElement.GetProperty("source").GetProperty("revision").GetString().Should().Be(PinnedRevision);
        document.RootElement.GetProperty("hop_length").GetInt32().Should().Be(512);
        document.RootElement.GetProperty("sampling_rate").GetInt32().Should().Be(24000);
    }
}
