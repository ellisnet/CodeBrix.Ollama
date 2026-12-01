using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.Globalization;
using System.Runtime.InteropServices;
using CodeBrix.Ollama.Core;

namespace CodeBrix.Ollama.ModelManager; //was previously: snac/snac.py@8f79a718, snac/layers.py@8f79a718, snac/vq.py@8f79a718;

/// <summary>
/// Writes the ONNX graph of a SNAC model's DECODER - quantized codes in, a waveform out - from its layout and
/// its plain decoder state dictionary, with the ONNX object model this library already reads and writes.
/// </summary>
/// <remarks>
/// <para>
/// THE GRAPH IS <c>SNAC.decode</c>, node for node, in the order the publisher's code runs it, and uses only
/// standard <c>ai.onnx</c> operators of opset 17: <c>Gather</c>, <c>Transpose</c>, <c>Conv</c>,
/// <c>ConvTranspose</c>, <c>Unsqueeze</c>, <c>Expand</c>, <c>Reshape</c>, <c>Add</c>, <c>Mul</c>, <c>Sin</c>
/// and <c>Tanh</c>. Every weight is a single-precision initializer inside the graph file itself.
/// </para>
/// <para>
/// FROM CODES TO THE LATENT. Each quantizer's codes are looked up in its codebook with <c>Gather</c>, turned
/// channels-first with <c>Transpose</c> and projected to the latent width with a one-tap <c>Conv</c>. A
/// quantizer whose stride is more than one then repeats every frame stride times, which is
/// <c>repeat_interleave</c> along the time axis: <c>Unsqueeze</c> a trailing axis, <c>Expand</c> it to the
/// stride and <c>Reshape</c> the last two axes into one. That is an exact copy of each value - no arithmetic -
/// and needs no shape computed at run time, because <c>Expand</c> broadcasts and <c>Reshape</c> keeps the leading
/// axes with <c>0</c> and works the last one out with <c>-1</c>. The quantizers' results are summed in order.
/// </para>
/// <para>
/// THE DECODER. <c>Snake1d</c> is <c>x + r * sin(alpha * x)^2</c>, with <c>r</c> = <c>1 / (alpha + 1e-9)</c>
/// worked out here once, at export time, and stored beside <c>alpha</c>; the square is <c>Mul</c> of the sine by
/// itself, which is what the framework computes for <c>pow(2)</c>. Every convolution carries its kernel,
/// strides, dilations, pads and group - and a transposed one its output padding - as explicit attributes, never
/// <c>auto_pad</c>. A residual unit's two lengths always agree (see <see cref="SnacResidualUnitLayout"/>), so the
/// shortcut is added as it is.
/// </para>
/// <para>
/// NOISE IS AN INPUT. The publisher's <c>NoiseBlock</c> draws <c>randn(B, 1, T)</c> afresh on every call, which
/// makes decoding different every time. Here each block's noise arrives through a graph input of its own -
/// <c>noise_0</c>, <c>noise_1</c> and so on, shaped <c>[1, 1, length]</c> at the length right after that block's
/// transposed convolution - so that whoever runs the graph supplies it, seeded if they want decoding to be
/// repeatable, and the block computes <c>x + noise * conv1x1(x)</c> exactly as the publisher's does.
/// </para>
/// <para>
/// The graph is deterministic: the same layout and the same state always give the same nodes, names and
/// initializers in the same order.
/// </para>
/// </remarks>
internal sealed class SnacDecoderGraphBuilder
{
    /// <summary>The <c>ai.onnx</c> operator set the graph is written against, and the only one it imports.</summary>
    internal const long OpsetVersion = 17;

    /// <summary>The ONNX IR version that goes with <see cref="OpsetVersion"/>.</summary>
    internal const long IrVersion = 8;

    /// <summary>The graph's name.</summary>
    internal const string GraphName = "snac_decoder";

    /// <summary>The producer the model names.</summary>
    internal const string ProducerName = "CodeBrix.Ollama.ModelManager";

    /// <summary>The axes initializer the repeat's <c>Unsqueeze</c> reads: a trailing axis on a rank-three tensor.</summary>
    internal const string UnsqueezeAxesName = "snac.repeat.unsqueeze_axes";

    /// <summary>The shape initializer the repeat's <c>Reshape</c> reads: keep two axes, join the rest.</summary>
    internal const string FlattenShapeName = "snac.repeat.flatten_shape";

    /// <summary>What the shape initializer the repeat's <c>Expand</c> reads is called, before its stride.</summary>
    internal const string ExpandShapePrefix = "snac.repeat.expand_shape_";

    /// <summary>What every node's output is called after the node's own name.</summary>
    internal const string OutputSuffix = "_output";

    private readonly SnacDecoderLayout _layout;
    private readonly IReadOnlyDictionary<string, SnacTensor> _state;
    private readonly HashSet<string> _used = new HashSet<string>(StringComparer.Ordinal);
    private readonly HashSet<string> _initializers = new HashSet<string>(StringComparer.Ordinal);
    private readonly OnnxGraphProto _graph = new OnnxGraphProto();

    private SnacDecoderGraphBuilder(SnacDecoderLayout layout, IReadOnlyDictionary<string, SnacTensor> state)
    {
        _layout = layout;
        _state = state;
    }

    /// <summary>
    /// Writes the decoder graph.
    /// </summary>
    /// <param name="layout">The model's layout.</param>
    /// <param name="state">
    /// The plain decoder state dictionary: every codebook, every folded convolution weight and bias and every
    /// <c>alpha</c>, keyed by the names the layout gives them, and nothing else.
    /// </param>
    /// <param name="producerVersion">The version the model records for its producer, or <see langword="null"/>.</param>
    /// <returns>The model, ready to write.</returns>
    /// <exception cref="ArgumentException">
    /// The state lacks a tensor the decoder needs, holds one of another shape, or holds one the decoder does not use.
    /// </exception>
    internal static OnnxModelProto Build(SnacDecoderLayout layout, IReadOnlyDictionary<string, SnacTensor> state,
        string producerVersion)
    {
        if (layout == null)
        {
            throw new ArgumentNullException(nameof(layout));
        }

        if (state == null)
        {
            throw new ArgumentNullException(nameof(state));
        }

        var builder = new SnacDecoderGraphBuilder(layout, state);
        var model = new OnnxModelProto
        {
            IrVersion = IrVersion,
            ProducerName = ProducerName,
            ProducerVersion = producerVersion,
            Graph = builder.BuildGraph()
        };
        model.OpsetImports.Add(new OnnxOperatorSetId { Domain = string.Empty, Version = OpsetVersion });
        return model;
    }

    private OnnxGraphProto BuildGraph()
    {
        _graph.Name = GraphName;
        _graph.DocString = "SNAC decoder: quantized codes to a waveform. Inputs codes_i (int64 code indices, " +
            "coarsest first) and noise_k (float32 standard normal noise, one per decoder block); output audio " +
            "(float32, one channel). See snac_decoder.json beside this file.";

        long coarsest = _layout.LatentPerCoarsest;
        foreach (SnacQuantizerLayout quantizer in _layout.Quantizers)
        {
            _graph.Inputs.Add(ValueInfo(quantizer.CodesInputName, OnnxTensorDataType.Int64,
                Fixed(1), Symbolic(quantizer.LengthPerCoarsest)));
        }

        foreach (SnacDecoderBlockLayout block in _layout.Blocks)
        {
            if (block.NoiseProjection != null)
            {
                _graph.Inputs.Add(ValueInfo(block.NoiseInputName, OnnxTensorDataType.Float,
                    Fixed(1), Fixed(1), Symbolic(block.LengthPerLatent * coarsest)));
            }
        }

        _graph.Outputs.Add(ValueInfo(SnacDecoderLayout.AudioOutputName, OnnxTensorDataType.Float,
            Fixed(1), Fixed(1), Symbolic(_layout.AudioPerLatent * coarsest)));

        string latent = FromCodes();
        Decode(latent);
        RequireEveryTensorUsed();
        return _graph;
    }

    /// <summary>
    /// <c>ResidualVectorQuantize.from_codes</c>: each quantizer's codes looked up, projected, repeated to the
    /// latent's length, and summed.
    /// </summary>
    /// <returns>The latent.</returns>
    private string FromCodes()
    {
        string sum = null;
        foreach (SnacQuantizerLayout quantizer in _layout.Quantizers)
        {
            string codebook = Weight(quantizer.CodebookName, quantizer.CodebookShape);
            string looked = Node("Gather", quantizer.Module + ".codebook.Gather",
                new[] { codebook, quantizer.CodesInputName }, Int("axis", 0));
            string channels = Node("Transpose", quantizer.Module + ".Transpose", new[] { looked },
                Ints("perm", 0, 2, 1));
            string projected = Conv(quantizer.OutProjection, channels);
            string repeated = quantizer.Stride == 1 ? projected : RepeatInterleave(quantizer, projected);
            sum = sum == null
                ? repeated
                : Node("Add", quantizer.Module + ".z_q.Add", new[] { sum, repeated });
        }

        return sum;
    }

    /// <summary>
    /// <c>repeat_interleave(stride, dim=-1)</c> on a <c>[1, C, T]</c> tensor, as an exact copy of every value.
    /// </summary>
    private string RepeatInterleave(SnacQuantizerLayout quantizer, string input)
    {
        string axes = Int64Constant(UnsqueezeAxesName, 3);
        string expand = Int64Constant(ExpandShapePrefix + quantizer.Stride.ToString(CultureInfo.InvariantCulture),
            1, 1, 1, quantizer.Stride);
        string flatten = Int64Constant(FlattenShapeName, 0, 0, -1);
        string module = quantizer.Module + ".repeat_interleave";

        string unsqueezed = Node("Unsqueeze", module + ".Unsqueeze", new[] { input, axes });
        string expanded = Node("Expand", module + ".Expand", new[] { unsqueezed, expand });
        return Node("Reshape", module + ".Reshape", new[] { expanded, flatten });
    }

    /// <summary>
    /// <c>Decoder.forward</c>, which ends in the graph's output.
    /// </summary>
    private void Decode(string x)
    {
        if (_layout.InputDepthwiseConv != null)
        {
            x = Conv(_layout.InputDepthwiseConv, x);
        }

        x = Conv(_layout.InputConv, x);
        foreach (SnacDecoderBlockLayout block in _layout.Blocks)
        {
            x = Snake(block.Snake, x);
            x = Conv(block.Upsample, x);
            if (block.NoiseProjection != null)
            {
                string module = block.Module + ".block.2";
                string projected = Conv(block.NoiseProjection, x);
                string scaled = Node("Mul", module + ".noise.Mul", new[] { block.NoiseInputName, projected });
                x = Node("Add", module + ".Add", new[] { x, scaled });
            }

            foreach (SnacResidualUnitLayout unit in block.ResidualUnits)
            {
                x = Residual(unit, x);
            }
        }

        x = Snake(_layout.FinalSnake, x);
        x = Conv(_layout.FinalConv, x);
        Node("Tanh", _layout.TanhModule + ".Tanh", new[] { x }, SnacDecoderLayout.AudioOutputName);
    }

    /// <summary><c>ResidualUnit.forward</c>: <c>x + block(x)</c>.</summary>
    private string Residual(SnacResidualUnitLayout unit, string x)
    {
        string y = Snake(unit.FirstSnake, x);
        y = Conv(unit.DilatedConv, y);
        y = Snake(unit.SecondSnake, y);
        y = Conv(unit.PointwiseConv, y);
        return Node("Add", unit.Module + ".Add", new[] { x, y });
    }

    /// <summary><c>snake(x, alpha)</c>: <c>x + (alpha + 1e-9).reciprocal() * sin(alpha * x).pow(2)</c>.</summary>
    private string Snake(SnacSnakeLayout snake, string x)
    {
        string alpha = Weight(snake.AlphaName, snake.AlphaShape);
        string reciprocal = FloatInitializer(snake.ReciprocalName, snake.AlphaShape,
            SnacSnakeLayout.Reciprocal(_state[snake.AlphaName].Values));

        string scaled = Node("Mul", snake.Module + ".alpha_x.Mul", new[] { alpha, x });
        string sine = Node("Sin", snake.Module + ".Sin", new[] { scaled });
        string square = Node("Mul", snake.Module + ".square.Mul", new[] { sine, sine });
        string term = Node("Mul", snake.Module + ".reciprocal.Mul", new[] { reciprocal, square });
        return Node("Add", snake.Module + ".Add", new[] { x, term });
    }

    /// <summary>A <c>Conv</c> or <c>ConvTranspose</c> with every attribute stated.</summary>
    private string Conv(SnacConvLayout conv, string x)
    {
        var inputs = new List<string> { x, Weight(conv.WeightName, conv.WeightShape) };
        if (conv.HasBias)
        {
            inputs.Add(Weight(conv.BiasName, new long[] { conv.OutChannels }));
        }

        var attributes = new List<OnnxAttributeProto>
        {
            Ints("dilations", conv.Dilation),
            Int("group", conv.Groups),
            Ints("kernel_shape", conv.Kernel)
        };
        if (conv.IsTransposed)
        {
            attributes.Add(Ints("output_padding", conv.OutputPadding));
        }

        attributes.Add(Ints("pads", conv.Padding, conv.Padding));
        attributes.Add(Ints("strides", conv.Stride));
        return Node(conv.OpType, conv.Module + "." + conv.OpType, inputs, attributes.ToArray());
    }

    /// <summary>Adds one node, whose attributes are already in name order, and returns its output.</summary>
    private string Node(string opType, string name, IReadOnlyList<string> inputs,
        params OnnxAttributeProto[] attributes)
    {
        return Node(opType, name, inputs, null, attributes);
    }

    private string Node(string opType, string name, IReadOnlyList<string> inputs, string output,
        params OnnxAttributeProto[] attributes)
    {
        var node = new OnnxNodeProto { OpType = opType, Name = name };
        node.Inputs.AddRange(inputs);
        node.Outputs.Add(output ?? name + OutputSuffix);
        node.Attributes.AddRange(attributes);
        _graph.Nodes.Add(node);
        return node.Outputs[0];
    }

    /// <summary>Adds a tensor of the state as an initializer, after checking its shape, and returns its name.</summary>
    private string Weight(string name, IReadOnlyList<long> shape)
    {
        if (!_state.TryGetValue(name, out SnacTensor tensor))
        {
            throw new ArgumentException("The SNAC decoder state has no tensor " + name + ", which the decoder " +
                "is built from.", "state");
        }

        if (!tensor.HasShape(shape))
        {
            throw new ArgumentException("The SNAC decoder state's tensor " + name + " is " +
                SnacTensor.Describe(tensor.Shape) + ", where the decoder needs " + SnacTensor.Describe(shape) + ".",
                "state");
        }

        _used.Add(name);
        return FloatInitializer(name, shape, tensor.Values);
    }

    private string FloatInitializer(string name, IReadOnlyList<long> shape, float[] values)
    {
        if (!_initializers.Add(name))
        {
            return name;
        }

        var tensor = new OnnxTensorProto
        {
            Name = name,
            DataType = (int)OnnxTensorDataType.Float,
            RawData = FloatBytes(values)
        };
        tensor.Dimensions.AddRange(shape);
        _graph.Initializers.Add(tensor);
        return name;
    }

    private string Int64Constant(string name, params long[] values)
    {
        if (!_initializers.Add(name))
        {
            return name;
        }

        var bytes = new byte[values.Length * sizeof(long)];
        for (int i = 0; i < values.Length; i++)
        {
            BinaryPrimitives.WriteInt64LittleEndian(bytes.AsSpan(i * sizeof(long)), values[i]);
        }

        var tensor = new OnnxTensorProto
        {
            Name = name,
            DataType = (int)OnnxTensorDataType.Int64,
            RawData = bytes
        };
        tensor.Dimensions.Add(values.Length);
        _graph.Initializers.Add(tensor);
        return name;
    }

    private void RequireEveryTensorUsed()
    {
        var unused = new List<string>();
        foreach (string name in _state.Keys)
        {
            if (!_used.Contains(name))
            {
                unused.Add(name);
            }
        }

        if (unused.Count > 0)
        {
            unused.Sort(StringComparer.Ordinal);
            throw new ArgumentException("The SNAC decoder state holds " + unused.Count + " tensors the decoder " +
                "does not use, so it is not the state of the model the layout describes: " +
                string.Join(", ", unused) + ".", "state");
        }
    }

    private static byte[] FloatBytes(float[] values)
    {
        if (BitConverter.IsLittleEndian)
        {
            return MemoryMarshal.AsBytes(values.AsSpan()).ToArray();
        }

        var bytes = new byte[values.Length * sizeof(float)];
        for (int i = 0; i < values.Length; i++)
        {
            BinaryPrimitives.WriteSingleLittleEndian(bytes.AsSpan(i * sizeof(float)), values[i]);
        }

        return bytes;
    }

    private static OnnxAttributeProto Int(string name, long value)
    {
        return OnnxAttributeProto.CreateInt(name, value);
    }

    private static OnnxAttributeProto Ints(string name, params long[] values)
    {
        var attribute = new OnnxAttributeProto { Name = name, AttributeType = (int)OnnxAttributeType.Ints };
        attribute.Ints.AddRange(values);
        return attribute;
    }

    private static OnnxTensorShapeDimension Fixed(long value)
    {
        return new OnnxTensorShapeDimension { DimensionValue = value };
    }

    private static OnnxTensorShapeDimension Symbolic(long multipleOfCoarsest)
    {
        return new OnnxTensorShapeDimension { DimensionParameter = SnacDecoderLayout.LengthName(multipleOfCoarsest) };
    }

    private static OnnxValueInfoProto ValueInfo(string name, OnnxTensorDataType type,
        params OnnxTensorShapeDimension[] dimensions)
    {
        var shape = new OnnxTensorShapeProto();
        shape.Dimensions.AddRange(dimensions);
        return new OnnxValueInfoProto
        {
            Name = name,
            Type = new OnnxTypeProto
            {
                TensorType = new OnnxTensorTypeProto { ElementType = (int)type, Shape = shape }
            }
        };
    }
}
