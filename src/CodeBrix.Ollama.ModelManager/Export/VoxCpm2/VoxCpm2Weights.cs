using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.IO;
using System.Runtime.InteropServices;
using System.Threading;
using System.Threading.Tasks;

namespace CodeBrix.Ollama.ModelManager;

/// <summary>
/// Where the VoxCPM2 graph builders take their weights from, one tensor at a time and by the name the graphs know
/// it by, so that a checkpoint of several gigabytes is never held in memory as a whole.
/// </summary>
internal interface IVoxCpm2Weights
{
    /// <summary>The shape of a tensor.</summary>
    /// <param name="name">The tensor.</param>
    /// <returns>Its dimensions, outermost first.</returns>
    IReadOnlyList<long> ShapeOf(string name);

    /// <summary>Reads a tensor as single-precision values in row-major order, folding it first when it is weight-normalized.</summary>
    /// <param name="name">The tensor.</param>
    /// <param name="cancellationToken">A token that cancels the read.</param>
    /// <returns>The values.</returns>
    Task<float[]> ReadAsync(string name, CancellationToken cancellationToken);

    /// <summary>Reads an integer tensor.</summary>
    /// <param name="name">The tensor.</param>
    /// <param name="cancellationToken">A token that cancels the read.</param>
    /// <returns>The values.</returns>
    Task<long[]> ReadIntegersAsync(string name, CancellationToken cancellationToken);

    /// <summary>
    /// Writes a tensor to a stream as little-endian single-precision values, a block at a time, for a tensor too
    /// large to hold as one array of floats beside its own bytes.
    /// </summary>
    /// <param name="name">The tensor.</param>
    /// <param name="destination">Where the values go.</param>
    /// <param name="cancellationToken">A token that cancels the copy.</param>
    /// <returns>A task that completes when every value is written.</returns>
    Task CopyFloatsAsync(string name, Stream destination, CancellationToken cancellationToken);
}

/// <summary>
/// The weights of one VoxCPM2 checkpoint file, read through its <see cref="VoxCpm2CheckpointPlan"/>: a tensor of
/// <c>BF16</c>, <c>F16</c> or <c>F32</c> is widened to single precision as it is read - exactly, for every one of
/// those types - a weight-normalized convolution is folded, and every value is checked to be finite.
/// </summary>
internal sealed class VoxCpm2CheckpointWeights : IVoxCpm2Weights
{
    /// <summary>How many values a streamed copy converts at a time.</summary>
    internal const int CopyBlockElements = 1 << 20;

    private readonly ICheckpointReader _reader;
    private readonly VoxCpm2CheckpointPlan _plan;
    private readonly string _source;
    private readonly HashSet<string> _read = new HashSet<string>(StringComparer.Ordinal);

    internal VoxCpm2CheckpointWeights(ICheckpointReader reader, VoxCpm2CheckpointPlan plan, string source)
    {
        _reader = reader ?? throw new ArgumentNullException(nameof(reader));
        _plan = plan ?? throw new ArgumentNullException(nameof(plan));
        _source = source;
    }

    /// <inheritdoc />
    public IReadOnlyList<long> ShapeOf(string name) => _plan.Find(name).Shape;

    /// <inheritdoc />
    public async Task<float[]> ReadAsync(string name, CancellationToken cancellationToken)
    {
        VoxCpm2PlannedTensor planned = _plan.Find(name);
        float[] values = await ReadFloatsAsync(planned.Source, cancellationToken).ConfigureAwait(false);
        if (planned.IsFolded)
        {
            float[] magnitude = await ReadFloatsAsync(planned.Magnitude, cancellationToken).ConfigureAwait(false);
            values = SnacWeightNorm.Fold(name, magnitude, values, planned.Shape);
            RequireFinite(values, 0, values.Length, name + " (folded)");
        }

        _read.Add(name);
        return values;
    }

    /// <inheritdoc />
    public async Task<long[]> ReadIntegersAsync(string name, CancellationToken cancellationToken)
    {
        VoxCpm2PlannedTensor planned = _plan.Find(name);
        CheckpointTensor tensor = planned.Source;
        byte[] bytes = await ReadBytesAsync(tensor, cancellationToken).ConfigureAwait(false);
        var values = new long[tensor.ElementCount];
        for (int i = 0; i < values.Length; i++)
        {
            values[i] = tensor.DataType == CheckpointDataType.I64
                ? BinaryPrimitives.ReadInt64LittleEndian(bytes.AsSpan(i * 8, 8))
                : tensor.DataType == CheckpointDataType.I32
                    ? BinaryPrimitives.ReadInt32LittleEndian(bytes.AsSpan(i * 4, 4))
                    : throw new CheckpointFormatException("The tensor \"" + tensor.Name + "\" in " + _source +
                        " is not an integer tensor.");
        }

        _read.Add(name);
        return values;
    }

    /// <inheritdoc />
    public async Task CopyFloatsAsync(string name, Stream destination, CancellationToken cancellationToken)
    {
        VoxCpm2PlannedTensor planned = _plan.Find(name);
        if (planned.IsFolded)
        {
            float[] folded = await ReadAsync(name, cancellationToken).ConfigureAwait(false);
            await destination.WriteAsync(MemoryMarshal.AsBytes(folded.AsSpan()).ToArray(), cancellationToken)
                .ConfigureAwait(false);
            return;
        }

        CheckpointTensor tensor = planned.Source;
        RequireFloat(tensor);
        int width = CheckpointDataTypes.GetByteWidth(tensor.DataType);
        var sourceBytes = new byte[CopyBlockElements * width];
        var values = new float[CopyBlockElements];
        var targetBytes = new byte[CopyBlockElements * sizeof(float)];
        long remaining = tensor.ElementCount;
        long position = 0;
        await using (Stream stream = await _reader.OpenTensorAsync(tensor, cancellationToken).ConfigureAwait(false))
        {
            while (remaining > 0)
            {
                int take = (int)Math.Min(remaining, CopyBlockElements);
                await stream.ReadExactlyAsync(sourceBytes.AsMemory(0, take * width), cancellationToken)
                    .ConfigureAwait(false);
                TensorDataConverter.Decode(new ReadOnlySpan<byte>(sourceBytes, 0, take * width), tensor.DataType,
                    new Span<float>(values, 0, take));
                RequireFinite(values, 0, take, "\"" + tensor.Name + "\"", position);
                MemoryMarshal.AsBytes(new ReadOnlySpan<float>(values, 0, take)).CopyTo(targetBytes);
                await destination.WriteAsync(targetBytes.AsMemory(0, take * sizeof(float)), cancellationToken)
                    .ConfigureAwait(false);
                remaining -= take;
                position += take;
            }
        }

        _read.Add(name);
    }

    /// <summary>
    /// Refuses an export that left a planned tensor unread: a weight the plan accepted and no graph used means the
    /// graphs are not the model the checkpoint holds.
    /// </summary>
    /// <exception cref="InvalidOperationException">A planned tensor was never read.</exception>
    internal void RequireEveryTensorRead()
    {
        var unread = new List<string>();
        foreach (VoxCpm2PlannedTensor planned in _plan.Reads)
        {
            if (!_read.Contains(planned.Name))
            {
                unread.Add(planned.Name);
            }
        }

        if (unread.Count > 0)
        {
            throw new InvalidOperationException("The VoxCPM2 export read the plan of " + _source + " and left " +
                unread.Count + " tensors unused: " + string.Join(", ", unread) + ".");
        }
    }

    private async Task<float[]> ReadFloatsAsync(CheckpointTensor tensor, CancellationToken cancellationToken)
    {
        RequireFloat(tensor);
        byte[] bytes = await ReadBytesAsync(tensor, cancellationToken).ConfigureAwait(false);
        var values = new float[tensor.ElementCount];
        TensorDataConverter.Decode(bytes, tensor.DataType, values);
        RequireFinite(values, 0, values.Length, "\"" + tensor.Name + "\"");
        return values;
    }

    private async Task<byte[]> ReadBytesAsync(CheckpointTensor tensor, CancellationToken cancellationToken)
    {
        var bytes = new byte[checked((int)tensor.ByteCount)];
        await using (Stream stream = await _reader.OpenTensorAsync(tensor, cancellationToken).ConfigureAwait(false))
        {
            await stream.ReadExactlyAsync(bytes, cancellationToken).ConfigureAwait(false);
        }

        return bytes;
    }

    private void RequireFloat(CheckpointTensor tensor)
    {
        if (!VoxCpm2CheckpointPlan.IsFloat(tensor.DataType))
        {
            throw new CheckpointFormatException("The tensor \"" + tensor.Name + "\" in " + _source + " is " +
                tensor.DataType + "; the VoxCPM2 export reads BF16, F16 and F32 weights.");
        }
    }

    private void RequireFinite(float[] values, int start, int count, string what, long offset = 0)
    {
        for (int i = start; i < start + count; i++)
        {
            if (!float.IsFinite(values[i]))
            {
                throw new CheckpointFormatException("The tensor " + what + " in " + _source + " holds a value that " +
                    "is not finite at position " + (offset + i) + ", which no trained VoxCPM2 model holds; it is " +
                    "refused rather than written into a graph.");
            }
        }
    }
}
