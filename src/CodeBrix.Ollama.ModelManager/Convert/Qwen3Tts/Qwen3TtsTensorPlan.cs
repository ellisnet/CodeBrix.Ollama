using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Threading;
using System.Threading.Tasks;

namespace CodeBrix.Ollama.ModelManager; //was previously: conversion/base.py@b12891, conversion/qwen3tts.py@b12891;

/// <summary>
/// The tensors one of Qwen3-TTS's two GGUF files carries, in the order they are written, each with the type the
/// engine's converter would choose for it and a callback that produces its values only when the file is written.
/// </summary>
/// <remarks>
/// <para>
/// THE TYPE RULE is the engine converter's, in its order: a type the model forces for a tensor by name comes first;
/// then every tensor of one dimension or fewer, and every normalization weight (a name ending in
/// <c>_norm.weight</c>), is 32-bit float whatever was forced; then a tensor nothing forced whose name does not end
/// in <c>.weight</c> - a bias, a snake parameter, a layer scale's <c>gamma</c> - is 32-bit float; and everything
/// else takes the file's type.
/// </para>
/// <para>
/// SHAPES are given the way the checkpoint holds them - torch's order, outermost first - and are written reversed,
/// which is ggml's order; the values are written in the checkpoint's order unchanged, so nothing is transposed.
/// Every value is widened to a 32-bit float before anything is done to it, exactly as the engine's converter widens
/// everything that is not already 16- or 32-bit float.
/// </para>
/// </remarks>
internal sealed class Qwen3TtsTensorPlan
{
    private readonly GgufFileType _fileType;
    private readonly List<GgufWriterTensor> _tensors = new List<GgufWriterTensor>();

    /// <summary>Starts a plan for a file of one type.</summary>
    /// <param name="fileType">The file type: F32, F16 or BF16.</param>
    internal Qwen3TtsTensorPlan(GgufFileType fileType)
    {
        _fileType = fileType;
    }

    /// <summary>The file type the plan was started for.</summary>
    internal GgufFileType FileType
    {
        get { return _fileType; }
    }

    /// <summary>The tensors, in the order they are written.</summary>
    internal IReadOnlyList<GgufWriterTensor> Tensors
    {
        get { return _tensors; }
    }

    /// <summary>How many values the planned tensors hold, which names the file's size class.</summary>
    internal long ParameterCount { get; private set; }

    /// <summary>Decides the type one tensor is written as.</summary>
    /// <param name="name">The tensor's GGUF name.</param>
    /// <param name="dimensions">How many dimensions it has once transformed.</param>
    /// <param name="forced">The type the model forces for it, or <see langword="null"/>.</param>
    /// <param name="fileType">The file type.</param>
    /// <returns>The ggml type.</returns>
    internal static GgufTensorType ChooseType(string name, int dimensions, GgufTensorType? forced,
        GgufFileType fileType)
    {
        if (dimensions <= 1 || name.EndsWith("_norm.weight", StringComparison.Ordinal))
        {
            return GgufTensorType.F32;
        }

        if (forced.HasValue)
        {
            return forced.Value;
        }

        if (!name.EndsWith(".weight", StringComparison.Ordinal) && !name.EndsWith(".lora_a", StringComparison.Ordinal)
            && !name.EndsWith(".lora_b", StringComparison.Ordinal))
        {
            return GgufTensorType.F32;
        }

        switch (fileType)
        {
            case GgufFileType.F32:
                return GgufTensorType.F32;
            case GgufFileType.F16:
                return GgufTensorType.F16;
            case GgufFileType.BF16:
                return GgufTensorType.BF16;
            default:
                throw new NotSupportedException("The file type " + fileType + " is not one this converter writes.");
        }
    }

    /// <summary>Plans a tensor whose values are copied out of the checkpoint unchanged but for their type.</summary>
    /// <param name="name">The GGUF name.</param>
    /// <param name="reader">The checkpoint the source is in.</param>
    /// <param name="source">The source tensor.</param>
    /// <param name="shape">
    /// The shape to give it, in torch's order, or <see langword="null"/> for the source's own; a reshape that
    /// keeps the value count and order, such as dropping a trailing dimension of one.
    /// </param>
    /// <param name="forced">The type the model forces, or <see langword="null"/>.</param>
    internal void AddCopy(string name, ICheckpointReader reader, CheckpointTensor source,
        IReadOnlyList<long> shape, GgufTensorType? forced)
    {
        IReadOnlyList<long> torchShape = shape ?? source.Shape;
        RequireCount(name, torchShape, source.ElementCount);
        GgufTensorType type = ChooseType(name, torchShape.Count, forced, _fileType);
        CheckpointTensor tensor = source;
        Add(name, type, torchShape, async (destination, cancellationToken) =>
        {
            using (Stream values = await reader.OpenTensorAsync(tensor, cancellationToken).ConfigureAwait(false))
            {
                await TensorDataConverter.ConvertAsync(values, destination, tensor.DataType, type,
                    tensor.ElementCount, 0, 1, cancellationToken).ConfigureAwait(false);
            }
        });
    }

    /// <summary>
    /// Plans a tensor that stacks several checkpoint tensors of one shape along a new outermost dimension, in the
    /// order given.
    /// </summary>
    /// <param name="name">The GGUF name.</param>
    /// <param name="reader">The checkpoint the sources are in.</param>
    /// <param name="sources">The sources, in stacking order.</param>
    /// <param name="forced">The type the model forces, or <see langword="null"/>.</param>
    internal void AddStack(string name, ICheckpointReader reader, IReadOnlyList<CheckpointTensor> sources,
        GgufTensorType? forced)
    {
        var shape = new List<long> { sources.Count };
        shape.AddRange(sources[0].Shape);
        for (int i = 1; i < sources.Count; i++)
        {
            RequireSameShape(name, sources[0], sources[i]);
        }

        GgufTensorType type = ChooseType(name, shape.Count, forced, _fileType);
        var parts = new List<CheckpointTensor>(sources);
        Add(name, type, shape, async (destination, cancellationToken) =>
        {
            foreach (CheckpointTensor part in parts)
            {
                using (Stream values = await reader.OpenTensorAsync(part, cancellationToken).ConfigureAwait(false))
                {
                    await TensorDataConverter.ConvertAsync(values, destination, part.DataType, type,
                        part.ElementCount, 0, 1, cancellationToken).ConfigureAwait(false);
                }
            }
        });
    }

    /// <summary>Plans a tensor whose values are computed when it is written.</summary>
    /// <param name="name">The GGUF name.</param>
    /// <param name="shape">Its shape, in torch's order.</param>
    /// <param name="forced">The type the model forces, or <see langword="null"/>.</param>
    /// <param name="compute">Produces the values, in torch's order.</param>
    internal void AddComputed(string name, IReadOnlyList<long> shape, GgufTensorType? forced,
        Func<CancellationToken, Task<float[]>> compute)
    {
        GgufTensorType type = ChooseType(name, shape.Count, forced, _fileType);
        long count = CheckpointDataTypes.ElementCount(shape, "tensor \"" + name + "\"");
        Add(name, type, shape, async (destination, cancellationToken) =>
        {
            float[] values = await compute(cancellationToken).ConfigureAwait(false);
            if (values.LongLength != count)
            {
                throw new InvalidOperationException("The tensor \"" + name + "\" was computed with " +
                    values.LongLength.ToString(CultureInfo.InvariantCulture) + " values where its shape holds " +
                    count.ToString(CultureInfo.InvariantCulture) + ".");
            }

            await TensorDataConverter.WriteAsync(destination, type, values, cancellationToken).ConfigureAwait(false);
        });
    }

    /// <summary>Plans a tensor with a writer of its own.</summary>
    /// <param name="name">The GGUF name.</param>
    /// <param name="type">The ggml type.</param>
    /// <param name="shape">Its shape, in torch's order.</param>
    /// <param name="write">Writes its values.</param>
    internal void Add(string name, GgufTensorType type, IReadOnlyList<long> shape, GgufTensorDataWriter write)
    {
        var dimensions = new List<long>(shape.Count);
        for (int i = shape.Count - 1; i >= 0; i--)
        {
            dimensions.Add(shape[i]);
        }

        long count = CheckpointDataTypes.ElementCount(shape, "tensor \"" + name + "\"");
        _tensors.Add(new GgufWriterTensor(name, type, dimensions, count * GgufTensorTypes.GetTypeSize(type), write));
        ParameterCount += count;
    }

    /// <summary>Reads a whole checkpoint tensor as 32-bit floats.</summary>
    /// <param name="reader">The checkpoint.</param>
    /// <param name="tensor">The tensor.</param>
    /// <param name="cancellationToken">A token that cancels the read.</param>
    /// <returns>Its values, in the checkpoint's order.</returns>
    internal static async Task<float[]> ReadAllAsync(ICheckpointReader reader, CheckpointTensor tensor,
        CancellationToken cancellationToken)
    {
        if (tensor.ElementCount > int.MaxValue / 8)
        {
            throw new CheckpointFormatException("The tensor \"" + tensor.Name + "\" is too large to be held whole.");
        }

        var bytes = new byte[tensor.ByteCount];
        using (Stream values = await reader.OpenTensorAsync(tensor, cancellationToken).ConfigureAwait(false))
        {
            await values.ReadExactlyAsync(bytes, cancellationToken).ConfigureAwait(false);
        }

        var result = new float[tensor.ElementCount];
        TensorDataConverter.Decode(bytes, tensor.DataType, result);
        return result;
    }

    /// <summary>The shape torch's <c>squeeze(-1)</c> leaves: the last dimension dropped when it is one.</summary>
    /// <param name="shape">The shape.</param>
    /// <returns>The squeezed shape.</returns>
    internal static IReadOnlyList<long> SqueezeLast(IReadOnlyList<long> shape)
    {
        if (shape.Count == 0 || shape[shape.Count - 1] != 1)
        {
            return shape;
        }

        var squeezed = new List<long>(shape.Count - 1);
        for (int i = 0; i < shape.Count - 1; i++)
        {
            squeezed.Add(shape[i]);
        }

        return squeezed;
    }

    private static void RequireCount(string name, IReadOnlyList<long> shape, long count)
    {
        if (CheckpointDataTypes.ElementCount(shape, "tensor \"" + name + "\"") != count)
        {
            throw new CheckpointFormatException("The tensor \"" + name + "\" cannot take the shape [" +
                string.Join(", ", shape) + "]: its source holds " + count.ToString(CultureInfo.InvariantCulture) +
                " values.");
        }
    }

    private static void RequireSameShape(string name, CheckpointTensor first, CheckpointTensor other)
    {
        bool same = first.Shape.Count == other.Shape.Count;
        for (int i = 0; same && i < first.Shape.Count; i++)
        {
            same = first.Shape[i] == other.Shape[i];
        }

        if (!same)
        {
            throw new CheckpointFormatException("The tensor \"" + name + "\" stacks \"" + first.Name + "\" [" +
                string.Join(", ", first.Shape) + "] with \"" + other.Name + "\" [" + string.Join(", ", other.Shape) +
                "], which have different shapes.");
        }
    }
}
