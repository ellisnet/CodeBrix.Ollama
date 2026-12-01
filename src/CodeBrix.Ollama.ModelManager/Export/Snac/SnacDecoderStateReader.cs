using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.IO;
using System.Threading;
using System.Threading.Tasks;

namespace CodeBrix.Ollama.ModelManager;

/// <summary>
/// Reads the tensors a <see cref="SnacCheckpointPlan"/> names out of a checkpoint and turns them into the plain
/// state dictionary the decoder graph is built from, folding every weight-normalized layer as it goes.
/// </summary>
/// <remarks>
/// Only the decoder's tensors are read. The checkpoint is never held in memory as a whole: each tensor is
/// streamed out of its container, converted and kept, and the encoder's tensors are never opened at all.
/// </remarks>
internal static class SnacDecoderStateReader
{
    /// <summary>
    /// Reads every tensor the plan names.
    /// </summary>
    /// <param name="reader">The checkpoint the plan was made from.</param>
    /// <param name="plan">The plan.</param>
    /// <param name="source">The checkpoint, for the messages.</param>
    /// <param name="cancellationToken">A token that cancels the reads.</param>
    /// <returns>The plain state dictionary, keyed by name, in the order the plan reads it.</returns>
    /// <exception cref="CheckpointFormatException">A value is not finite, or a layer cannot be folded.</exception>
    internal static async Task<IReadOnlyDictionary<string, SnacTensor>> ReadAsync(ICheckpointReader reader,
        SnacCheckpointPlan plan, string source, CancellationToken cancellationToken)
    {
        if (reader == null)
        {
            throw new ArgumentNullException(nameof(reader));
        }

        if (plan == null)
        {
            throw new ArgumentNullException(nameof(plan));
        }

        var state = new Dictionary<string, SnacTensor>(plan.Reads.Count, StringComparer.Ordinal);
        foreach (SnacPlannedTensor read in plan.Reads)
        {
            cancellationToken.ThrowIfCancellationRequested();
            float[] values = await ReadFloatsAsync(reader, read.Source, source, cancellationToken)
                .ConfigureAwait(false);
            if (read.IsFolded)
            {
                float[] magnitude = await ReadFloatsAsync(reader, read.Magnitude, source, cancellationToken)
                    .ConfigureAwait(false);
                values = SnacWeightNorm.Fold(read.Name, magnitude, values, read.Shape);
                RequireFinite(values, read.Name + " (folded)", source);
            }

            state.Add(read.Name, new SnacTensor(read.Name, read.Shape, values));
        }

        return state;
    }

    private static async Task<float[]> ReadFloatsAsync(ICheckpointReader reader, CheckpointTensor tensor,
        string source, CancellationToken cancellationToken)
    {
        if (tensor.DataType != CheckpointDataType.F32)
        {
            throw new CheckpointFormatException("The tensor \"" + tensor.Name + "\" in " + source + " is " +
                tensor.DataType + "; the SNAC export reads single-precision (F32) checkpoints only.");
        }

        var bytes = new byte[checked((int)tensor.ByteCount)];
        await using (Stream stream = await reader.OpenTensorAsync(tensor, cancellationToken).ConfigureAwait(false))
        {
            await stream.ReadExactlyAsync(bytes, cancellationToken).ConfigureAwait(false);
        }

        var values = new float[tensor.ElementCount];
        for (int i = 0; i < values.Length; i++)
        {
            values[i] = BinaryPrimitives.ReadSingleLittleEndian(bytes.AsSpan(i * sizeof(float), sizeof(float)));
        }

        RequireFinite(values, "\"" + tensor.Name + "\"", source);
        return values;
    }

    private static void RequireFinite(float[] values, string what, string source)
    {
        for (int i = 0; i < values.Length; i++)
        {
            if (!float.IsFinite(values[i]))
            {
                throw new CheckpointFormatException("The tensor " + what + " in " + source + " holds a value " +
                    "that is not finite at position " + i + ", which no trained SNAC model holds; it is refused " +
                    "rather than written into the graph.");
            }
        }
    }
}
