using System;
using System.Collections.Generic;
using System.IO;
using System.Runtime.InteropServices;
using System.Threading;
using System.Threading.Tasks;

namespace CodeBrix.Ollama.ModelManager.Tests;

/// <summary>
/// The weights of the tiny VoxCPM2 model held in memory, as the graph builders read them: every
/// <c>model.safetensors</c> tensor at its bfloat16 value, and every audio VAE tensor already folded - each
/// <c>&lt;module&gt;.weight</c> worked out here from <c>weight_g</c> and <c>weight_v</c> in double precision, so that
/// a builder test needs no checkpoint file and checks against values computed independently of the exporter.
/// </summary>
internal sealed class VoxCpm2MemoryWeights : IVoxCpm2Weights
{
    private readonly Dictionary<string, KeyValuePair<long[], float[]>> _tensors =
        new Dictionary<string, KeyValuePair<long[], float[]>>(StringComparer.Ordinal);

    private readonly Dictionary<string, long[]> _integers = new Dictionary<string, long[]>(StringComparer.Ordinal);

    /// <summary>The names read so far.</summary>
    internal HashSet<string> Read { get; } = new HashSet<string>(StringComparer.Ordinal);

    /// <summary>Every name the source holds.</summary>
    internal IEnumerable<string> Names
    {
        get
        {
            foreach (string name in _tensors.Keys)
            {
                yield return name;
            }

            foreach (string name in _integers.Keys)
            {
                yield return name;
            }
        }
    }

    /// <summary>The model's weights, from <see cref="VoxCpm2TestModel.ModelInventory"/>.</summary>
    internal static VoxCpm2MemoryWeights Model(VoxCpm2TestModel.Shape shape = null)
    {
        var weights = new VoxCpm2MemoryWeights();
        foreach (KeyValuePair<string, long[]> entry in VoxCpm2TestModel.ModelInventory(shape))
        {
            weights._tensors[entry.Key] = new KeyValuePair<long[], float[]>(entry.Value,
                VoxCpm2TestModel.Bf16Values(entry.Key, VoxCpm2TestModel.Count(entry.Value)));
        }

        return weights;
    }

    /// <summary>The audio VAE decoder's weights, folded, from <see cref="VoxCpm2TestModel.AudioVaeInventory"/>.</summary>
    internal static VoxCpm2MemoryWeights AudioVae(VoxCpm2TestModel.Shape shape = null)
    {
        var weights = new VoxCpm2MemoryWeights();
        var inventory = VoxCpm2TestModel.AudioVaeInventory(shape, includeEncoder: false);
        var shapes = new Dictionary<string, long[]>(StringComparer.Ordinal);
        foreach (KeyValuePair<string, long[]> entry in inventory)
        {
            shapes[entry.Key] = entry.Value;
        }

        foreach (KeyValuePair<string, long[]> entry in inventory)
        {
            string name = entry.Key;
            if (name.EndsWith("sr_bin_boundaries", StringComparison.Ordinal))
            {
                weights._integers[name] = Array.ConvertAll(VoxCpm2TestModel.Boundaries, value => (long)value);
            }
            else if (name.EndsWith(".weight_v", StringComparison.Ordinal))
            {
                string module = name.Substring(0, name.Length - ".weight_v".Length);
                float[] v = VoxCpm2TestModel.Values(name, VoxCpm2TestModel.Count(entry.Value));
                float[] g = VoxCpm2TestModel.Values(module + ".weight_g", entry.Value[0]);
                weights._tensors[module + ".weight"] = new KeyValuePair<long[], float[]>(entry.Value,
                    Fold(g, v, entry.Value));
            }
            else if (!name.EndsWith(".weight_g", StringComparison.Ordinal))
            {
                weights._tensors[name] = new KeyValuePair<long[], float[]>(entry.Value,
                    VoxCpm2TestModel.Values(name, VoxCpm2TestModel.Count(entry.Value)));
            }
        }

        return weights;
    }

    /// <summary>A tensor's values, without marking it read.</summary>
    internal float[] Peek(string name) => _tensors[name].Value;

    /// <summary><c>w = g * v / ||v||</c>, the norm over every dimension but the first, in double precision.</summary>
    internal static float[] Fold(float[] g, float[] v, long[] shape)
    {
        long rows = shape[0];
        long length = v.LongLength / rows;
        var weight = new float[v.Length];
        for (long row = 0; row < rows; row++)
        {
            double sum = 0;
            for (long i = 0; i < length; i++)
            {
                sum += (double)v[(row * length) + i] * v[(row * length) + i];
            }

            double scale = g[row] / Math.Sqrt(sum);
            for (long i = 0; i < length; i++)
            {
                weight[(row * length) + i] = (float)(v[(row * length) + i] * scale);
            }
        }

        return weight;
    }

    public IReadOnlyList<long> ShapeOf(string name)
    {
        if (_tensors.TryGetValue(name, out KeyValuePair<long[], float[]> tensor))
        {
            return tensor.Key;
        }

        return new long[] { _integers[name].Length };
    }

    public Task<float[]> ReadAsync(string name, CancellationToken cancellationToken)
    {
        if (!_tensors.TryGetValue(name, out KeyValuePair<long[], float[]> tensor))
        {
            throw new KeyNotFoundException("The tiny model has no tensor " + name + ".");
        }

        Read.Add(name);
        return Task.FromResult((float[])tensor.Value.Clone());
    }

    public Task<long[]> ReadIntegersAsync(string name, CancellationToken cancellationToken)
    {
        Read.Add(name);
        return Task.FromResult(_integers[name]);
    }

    public async Task CopyFloatsAsync(string name, Stream destination, CancellationToken cancellationToken)
    {
        float[] values = await ReadAsync(name, cancellationToken);
        byte[] bytes = MemoryMarshal.AsBytes(values.AsSpan()).ToArray();
        await destination.WriteAsync(bytes, cancellationToken);
    }
}
