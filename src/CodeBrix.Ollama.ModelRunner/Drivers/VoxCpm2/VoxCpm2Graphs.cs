using System;
using System.Collections.Generic;
using System.Threading;
using System.Threading.Tasks;

namespace CodeBrix.Ollama.ModelRunner;

/// <summary>
/// VoxCPM2's seven graphs, loaded once for the life of a model and released together. About 3.3 GB of weights
/// at the published 8-bit precision: the text-semantic LM is 1.5 GB, the token embedding 0.6 GB, the residual
/// LM 0.46 GB, the local encoder and the diffusion transformer 0.24 GB each, the audio decoder 0.18 GB and the
/// heads 34 MB.
/// </summary>
internal sealed class VoxCpm2Graphs : IDisposable, IAsyncDisposable
{
    private readonly Dictionary<string, IOnnxModel> graphs;
    private int disposed;

    /// <summary>Takes ownership of a graph for every role.</summary>
    /// <param name="graphs">The graphs by role.</param>
    internal VoxCpm2Graphs(IReadOnlyDictionary<string, IOnnxModel> graphs)
    {
        this.graphs = new Dictionary<string, IOnnxModel>(StringComparer.Ordinal);
        foreach (string role in VoxCpm2Bundle.Roles)
        {
            if (!graphs.TryGetValue(role, out IOnnxModel graph) || graph == null)
            {
                throw new ArgumentException($"There is no {role} graph.", nameof(graphs));
            }

            this.graphs[role] = graph;
        }
    }

    /// <summary>The token embedding.</summary>
    internal IOnnxModel TextEmbedding => graphs[VoxCpm2Bundle.TextEmbeddingRole];

    /// <summary>The text-semantic LM with its FSQ.</summary>
    internal IOnnxModel BaseLm => graphs[VoxCpm2Bundle.BaseLmRole];

    /// <summary>The residual acoustic LM.</summary>
    internal IOnnxModel ResidualLm => graphs[VoxCpm2Bundle.ResidualLmRole];

    /// <summary>The local encoder.</summary>
    internal IOnnxModel LocalEncoder => graphs[VoxCpm2Bundle.LocalEncoderRole];

    /// <summary>The local diffusion transformer.</summary>
    internal IOnnxModel LocalDit => graphs[VoxCpm2Bundle.LocalDitRole];

    /// <summary>The heads.</summary>
    internal IOnnxModel Heads => graphs[VoxCpm2Bundle.HeadsRole];

    /// <summary>The audio VAE decoder.</summary>
    internal IOnnxModel AudioDecoder => graphs[VoxCpm2Bundle.AudioDecoderRole];

    /// <summary>Loads every graph a bundle names, largest first, holding each to the bundle as it comes.</summary>
    /// <param name="bundle">The bundle's metadata.</param>
    /// <param name="files">The bundle's files.</param>
    /// <param name="options">How the graphs are loaded and run.</param>
    /// <param name="cancellationToken">A token to cancel the load.</param>
    /// <returns>The graphs.</returns>
    /// <exception cref="ModelLoadException">A graph cannot be loaded or is not the one the metadata describes.</exception>
    internal static async Task<VoxCpm2Graphs> LoadAsync(
        VoxCpm2Bundle bundle,
        IReadOnlyDictionary<string, string> files,
        OnnxRunnerOptions options,
        CancellationToken cancellationToken)
    {
        Dictionary<string, IOnnxModel> loaded = new Dictionary<string, IOnnxModel>(StringComparer.Ordinal);
        try
        {
            foreach (string role in VoxCpm2Bundle.Roles)
            {
                IOnnxModel graph = await OnnxModel
                    .LoadFromFilesAsync(files, bundle.Graph(role).File, options, cancellationToken)
                    .ConfigureAwait(false);
                loaded[role] = graph;
                bundle.CheckGraph(role, graph.Metadata);
            }

            return new VoxCpm2Graphs(loaded);
        }
        catch
        {
            foreach (IOnnxModel graph in loaded.Values) await graph.DisposeAsync().ConfigureAwait(false);
            throw;
        }
    }

    /// <summary>Releases every graph's weights.</summary>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref disposed, 1) != 0) return;
        foreach (IOnnxModel graph in graphs.Values) graph.Dispose();
    }

    /// <summary>Releases every graph's weights.</summary>
    /// <returns>A task that completes when they are released.</returns>
    public async ValueTask DisposeAsync()
    {
        if (Interlocked.Exchange(ref disposed, 1) != 0) return;
        foreach (IOnnxModel graph in graphs.Values) await graph.DisposeAsync().ConfigureAwait(false);
    }
}
