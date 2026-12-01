using System.Collections.Generic;
using System.Threading.Tasks;
using CodeBrix.Ollama.ModelRunner;
using Xunit;

namespace CodeBrix.Ollama.ModelRunner.Tests;

/// <summary>
/// Saves a graph <see cref="OnnxGraphWriter"/> wrote into a scratch folder and loads it through the public
/// entry point, so that a test exercises exactly what an application's load does: the reader, the refusals,
/// the kernels' preparation and the run.
/// </summary>
internal static class OnnxTestGraphs
{
    /// <summary>Loads a graph.</summary>
    /// <param name="graph">The graph.</param>
    /// <param name="options">The options, or <see langword="null"/> for the defaults.</param>
    /// <returns>The loaded model, for the caller to dispose.</returns>
    internal static async Task<IOnnxModel> LoadAsync(OnnxGraphWriter graph, OnnxRunnerOptions options = null)
    {
        using var scratch = new TempScratchDirectory();
        string path = graph.Save(scratch.Combine("model.onnx"));
        return await OnnxModel.LoadAsync(path, options, TestContext.Current.CancellationToken);
    }

    /// <summary>Loads a graph, runs it once and hands back its output <c>y</c>.</summary>
    /// <param name="graph">The graph.</param>
    /// <param name="inputs">The inputs, by name.</param>
    /// <param name="options">The options, or <see langword="null"/> for the defaults.</param>
    /// <returns>The output.</returns>
    internal static async Task<OnnxTensor> RunAsync(
        OnnxGraphWriter graph, IReadOnlyDictionary<string, OnnxTensor> inputs, OnnxRunnerOptions options = null)
    {
        await using IOnnxModel model = await LoadAsync(graph, options);
        return model.Run(inputs)["y"];
    }
}
