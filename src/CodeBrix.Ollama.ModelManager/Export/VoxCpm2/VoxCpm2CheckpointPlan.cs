using System;
using System.Collections.Generic;
using System.Globalization;
using System.Text;

namespace CodeBrix.Ollama.ModelManager;

/// <summary>
/// Every tensor of one VoxCPM2 checkpoint file, accounted for against the model's layout before a value is read:
/// which tensors the graphs are built from, which are left behind on purpose (the audio VAE's encoder), and how the
/// file names its weight-normalized layers.
/// </summary>
/// <remarks>
/// <para>
/// NOTHING IS LEFT OVER. A tensor the layout does not name is refused rather than dropped, because a file that
/// holds one is not the model its configuration describes, and graphs exported from it would be wrong in a way
/// nothing downstream could see. Every tensor the graphs read must be present, of a floating-point type the
/// reader widens (<c>BF16</c>, <c>F16</c> or <c>F32</c>) and exactly the shape the layout gives it. A tensor the
/// export leaves behind may be missing - a VAE file without its encoder still decodes - but one that is present
/// is held to the same name and shape rules.
/// </para>
/// <para>
/// A weight-normalized convolution is named in one of the two ways <see cref="SnacWeightNorm"/> describes -
/// <c>weight_g</c>/<c>weight_v</c>, which <c>audiovae.pth</c> uses, or the parametrization API's
/// <c>original0</c>/<c>original1</c> - and each layer is read the way the file names it. A layer named both ways,
/// or with one half of a pair and not the other, is refused.
/// </para>
/// </remarks>
internal sealed class VoxCpm2CheckpointPlan
{
    /// <summary>How many unrecognised tensor names a refusal lists before it says how many more there are.</summary>
    internal const int NamesListed = 8;

    private readonly Dictionary<string, VoxCpm2PlannedTensor> _byName;

    private VoxCpm2CheckpointPlan(IReadOnlyList<VoxCpm2PlannedTensor> reads, IReadOnlyList<string> consumed,
        IReadOnlyList<string> skipped, string weightNormNaming, string dataTypes)
    {
        Reads = reads;
        Consumed = consumed;
        Skipped = skipped;
        WeightNormNaming = weightNormNaming;
        DataTypes = dataTypes;
        _byName = new Dictionary<string, VoxCpm2PlannedTensor>(reads.Count, StringComparer.Ordinal);
        foreach (VoxCpm2PlannedTensor read in reads)
        {
            _byName.Add(read.Name, read);
        }
    }

    /// <summary>The tensors the graphs are built from, in the order the layout names them.</summary>
    internal IReadOnlyList<VoxCpm2PlannedTensor> Reads { get; }

    /// <summary>The checkpoint names the export reads, in the order the checkpoint holds them.</summary>
    internal IReadOnlyList<string> Consumed { get; }

    /// <summary>The checkpoint names the export leaves behind on purpose, in the order the checkpoint holds them.</summary>
    internal IReadOnlyList<string> Skipped { get; }

    /// <summary>
    /// How the file names its weight-normalized layers - <c>weight_g/weight_v</c>, <c>parametrizations</c> or
    /// <c>mixed</c> - or <see langword="null"/> when it has none.
    /// </summary>
    internal string WeightNormNaming { get; }

    /// <summary>The element types of the tensors read, for example <c>BF16</c>, joined with <c>+</c> when there are several.</summary>
    internal string DataTypes { get; }

    /// <summary>Finds a planned tensor by the name the graphs know it by.</summary>
    /// <param name="name">The name.</param>
    /// <returns>The tensor.</returns>
    /// <exception cref="ArgumentException">The plan has no such tensor.</exception>
    internal VoxCpm2PlannedTensor Find(string name)
    {
        if (!_byName.TryGetValue(name, out VoxCpm2PlannedTensor read))
        {
            throw new ArgumentException("The VoxCPM2 plan has no tensor " + name + ".", nameof(name));
        }

        return read;
    }

    /// <summary>
    /// Accounts for every tensor of <c>model.safetensors</c>: every one is read, and nothing else may be there.
    /// </summary>
    /// <param name="tensors">The tensors, as the reader lists them.</param>
    /// <param name="config">The configuration.</param>
    /// <param name="source">The file, for the messages.</param>
    /// <returns>The plan.</returns>
    /// <exception cref="CheckpointFormatException">A tensor is missing, unknown, of another shape or not floating point.</exception>
    internal static VoxCpm2CheckpointPlan CreateModel(IReadOnlyList<CheckpointTensor> tensors, VoxCpm2Config config,
        string source)
    {
        if (tensors == null)
        {
            throw new ArgumentNullException(nameof(tensors));
        }

        if (config == null)
        {
            throw new ArgumentNullException(nameof(config));
        }

        var planner = new Planner(tensors, source, "a VoxCPM2 model with this configuration");
        foreach (KeyValuePair<string, long[]> expected in VoxCpm2ModelLayout.Tensors(config))
        {
            planner.Plain(expected.Key, expected.Value, true);
        }

        return planner.Finish();
    }

    /// <summary>
    /// Accounts for every tensor of <c>audiovae.pth</c>'s state dictionary: the decoder is read, folding every
    /// weight-normalized layer; the encoder is recognised and left behind.
    /// </summary>
    /// <param name="tensors">The tensors, as the reader lists them.</param>
    /// <param name="layout">The audio VAE's layout.</param>
    /// <param name="source">The file, for the messages.</param>
    /// <returns>The plan.</returns>
    /// <exception cref="CheckpointFormatException">A decoder tensor is missing, a tensor is unknown or of another shape.</exception>
    internal static VoxCpm2CheckpointPlan CreateAudioVae(IReadOnlyList<CheckpointTensor> tensors,
        VoxCpm2AudioVaeLayout layout, string source)
    {
        if (tensors == null)
        {
            throw new ArgumentNullException(nameof(tensors));
        }

        if (layout == null)
        {
            throw new ArgumentNullException(nameof(layout));
        }

        var planner = new Planner(tensors, source, "a VoxCPM2 audio VAE with this configuration");
        if (layout.Config.SrBinBoundaries != null)
        {
            planner.Boundaries(VoxCpm2AudioVaeLayout.BoundariesName, layout.Config.SrBinBoundaries.Count);
        }

        foreach (VoxCpm2ConvLayout conv in layout.DecodeConvs)
        {
            planner.Conv(conv, true);
        }

        foreach (VoxCpm2SnakeLayout snake in layout.DecodeSnakes)
        {
            planner.Plain(snake.AlphaName, snake.AlphaShape, true);
        }

        foreach (VoxCpm2DecoderBlockLayout block in layout.Blocks)
        {
            if (block.ConditionModule != null)
            {
                planner.Plain(block.ScaleTableName, new long[] { layout.Buckets, block.InChannels }, true);
                planner.Plain(block.BiasTableName, new long[] { layout.Buckets, block.InChannels }, true);
            }
        }

        foreach (VoxCpm2ConvLayout conv in layout.EncoderConvs)
        {
            planner.Conv(conv, false);
        }

        foreach (VoxCpm2SnakeLayout snake in layout.EncoderSnakes)
        {
            planner.Plain(snake.AlphaName, snake.AlphaShape, false);
        }

        return planner.Finish();
    }

    /// <summary>Whether a checkpoint element type is one the export widens to single precision.</summary>
    internal static bool IsFloat(CheckpointDataType type)
        => type == CheckpointDataType.BF16 || type == CheckpointDataType.F16 || type == CheckpointDataType.F32;

    /// <summary>The bookkeeping of one plan: which checkpoint names have been claimed, and for what.</summary>
    private sealed class Planner
    {
        private readonly IReadOnlyList<CheckpointTensor> _tensors;
        private readonly Dictionary<string, CheckpointTensor> _byName;
        private readonly HashSet<string> _consumed = new HashSet<string>(StringComparer.Ordinal);
        private readonly HashSet<string> _skipped = new HashSet<string>(StringComparer.Ordinal);
        private readonly HashSet<string> _planned = new HashSet<string>(StringComparer.Ordinal);
        private readonly List<VoxCpm2PlannedTensor> _reads = new List<VoxCpm2PlannedTensor>();
        private readonly SortedSet<string> _namings = new SortedSet<string>(StringComparer.Ordinal);
        private readonly SortedSet<string> _types = new SortedSet<string>(StringComparer.Ordinal);
        private readonly string _source;
        private readonly string _model;

        internal Planner(IReadOnlyList<CheckpointTensor> tensors, string source, string model)
        {
            _tensors = tensors;
            _source = source;
            _model = model;
            _byName = new Dictionary<string, CheckpointTensor>(tensors.Count, StringComparer.Ordinal);
            foreach (CheckpointTensor tensor in tensors)
            {
                if (!_byName.TryAdd(tensor.Name, tensor))
                {
                    throw new CheckpointFormatException("The checkpoint " + source + " holds the tensor \"" +
                        tensor.Name + "\" twice.");
                }
            }
        }

        internal void Plain(string name, IReadOnlyList<long> shape, bool read)
        {
            if (!_byName.TryGetValue(name, out CheckpointTensor tensor))
            {
                if (read)
                {
                    throw new CheckpointFormatException("The checkpoint " + _source + " has no tensor \"" + name +
                        "\", which the VoxCPM2 graphs are built from.");
                }

                return;
            }

            RequireFloat(tensor, shape);
            Claim(tensor.Name, read);
            if (read)
            {
                Plan(new VoxCpm2PlannedTensor(name, shape, tensor, null));
            }
        }

        internal void Boundaries(string name, int count)
        {
            if (!_byName.TryGetValue(name, out CheckpointTensor tensor))
            {
                throw new CheckpointFormatException("The checkpoint " + _source + " has no tensor \"" + name +
                    "\", the sample-rate bucket boundaries the decoder is conditioned with.");
            }

            if (tensor.DataType != CheckpointDataType.I32 && tensor.DataType != CheckpointDataType.I64)
            {
                throw new CheckpointFormatException("The tensor \"" + name + "\" in " + _source + " is " +
                    tensor.DataType + "; the bucket boundaries are integers.");
            }

            long[] shape = { count };
            if (!SnacTensor.SameShape(tensor.Shape, shape))
            {
                throw new CheckpointFormatException("The tensor \"" + name + "\" in " + _source + " is " +
                    SnacTensor.Describe(tensor.Shape) + ", where the configuration lists " +
                    count.ToString(CultureInfo.InvariantCulture) + " boundaries.");
            }

            Claim(name, true);
            Plan(new VoxCpm2PlannedTensor(name, shape, tensor, null));
        }

        internal void Conv(VoxCpm2ConvLayout conv, bool read)
        {
            CheckpointTensor magnitude = Find(conv.Module + SnacWeightNorm.ParametrizationMagnitudeSuffix);
            CheckpointTensor direction = Find(conv.Module + SnacWeightNorm.ParametrizationDirectionSuffix);
            CheckpointTensor legacyMagnitude = Find(conv.Module + SnacWeightNorm.LegacyMagnitudeSuffix);
            CheckpointTensor legacyDirection = Find(conv.Module + SnacWeightNorm.LegacyDirectionSuffix);
            bool modern = magnitude != null || direction != null;
            bool legacy = legacyMagnitude != null || legacyDirection != null;
            CheckpointTensor bias = conv.HasBias ? Find(conv.BiasName) : null;

            if (modern && legacy)
            {
                throw new CheckpointFormatException("The checkpoint " + _source + " names the weight-normalized " +
                    "layer " + conv.Module + " both ways - parametrizations.weight.original0/1 and weight_g/" +
                    "weight_v - so which of the two the model uses is not decided.");
            }

            if (!modern && !legacy)
            {
                if (read)
                {
                    throw new CheckpointFormatException("The checkpoint " + _source + " has no weight for the " +
                        "layer " + conv.Module + ", which the VoxCPM2 audio VAE decoder is built from: it holds " +
                        "neither " + conv.Module + SnacWeightNorm.LegacyMagnitudeSuffix + " and " + conv.Module +
                        SnacWeightNorm.LegacyDirectionSuffix + " nor " + conv.Module +
                        SnacWeightNorm.ParametrizationMagnitudeSuffix + " and " + conv.Module +
                        SnacWeightNorm.ParametrizationDirectionSuffix + ".");
                }

                if (bias != null)
                {
                    throw new CheckpointFormatException("The checkpoint " + _source + " holds \"" + bias.Name +
                        "\" but no weight for the layer " + conv.Module + ".");
                }

                return;
            }

            if (legacy)
            {
                magnitude = legacyMagnitude;
                direction = legacyDirection;
            }

            if (magnitude == null || direction == null)
            {
                string present = (magnitude ?? direction).Name;
                throw new CheckpointFormatException("The checkpoint " + _source + " holds \"" + present + "\" but " +
                    "not the other half of the weight-normalized layer " + conv.Module + ".");
            }

            RequireFloat(magnitude, conv.MagnitudeShape);
            RequireFloat(direction, conv.WeightShape);
            Claim(magnitude.Name, read);
            Claim(direction.Name, read);
            _namings.Add(legacy ? SnacWeightNorm.LegacyNaming : SnacWeightNorm.ParametrizationNaming);
            if (read)
            {
                Plan(new VoxCpm2PlannedTensor(conv.WeightName, conv.WeightShape, direction, magnitude));
            }

            if (!conv.HasBias)
            {
                return;
            }

            long[] biasShape = { conv.OutChannels };
            if (bias == null)
            {
                if (read)
                {
                    throw new CheckpointFormatException("The checkpoint " + _source + " has no tensor \"" +
                        conv.BiasName + "\", which the VoxCPM2 audio VAE decoder is built from.");
                }

                return;
            }

            RequireFloat(bias, biasShape);
            Claim(bias.Name, read);
            if (read)
            {
                Plan(new VoxCpm2PlannedTensor(conv.BiasName, biasShape, bias, null));
            }
        }

        internal VoxCpm2CheckpointPlan Finish()
        {
            var unknown = new List<string>();
            var consumed = new List<string>();
            var skipped = new List<string>();
            foreach (CheckpointTensor tensor in _tensors)
            {
                if (_consumed.Contains(tensor.Name))
                {
                    consumed.Add(tensor.Name);
                }
                else if (_skipped.Contains(tensor.Name))
                {
                    skipped.Add(tensor.Name);
                }
                else
                {
                    unknown.Add(tensor.Name);
                }
            }

            if (unknown.Count > 0)
            {
                var message = new StringBuilder();
                message.Append("The checkpoint ").Append(_source).Append(" holds ")
                    .Append(unknown.Count.ToString(CultureInfo.InvariantCulture))
                    .Append(unknown.Count == 1 ? " tensor" : " tensors")
                    .Append(" that ").Append(_model).Append(" does not have, so it is not a checkpoint this export ")
                    .Append("recognises: ");
                for (int i = 0; i < unknown.Count && i < NamesListed; i++)
                {
                    message.Append(i == 0 ? "\"" : ", \"").Append(unknown[i]).Append('"');
                }

                if (unknown.Count > NamesListed)
                {
                    message.Append(" and ").Append((unknown.Count - NamesListed).ToString(CultureInfo.InvariantCulture))
                        .Append(" more");
                }

                throw new CheckpointFormatException(message.Append('.').ToString());
            }

            string naming = _namings.Count == 0 ? null
                : _namings.Count == 1 ? _namings.Min
                : "mixed";
            return new VoxCpm2CheckpointPlan(_reads, consumed, skipped, naming, string.Join("+", _types));
        }

        private CheckpointTensor Find(string name)
        {
            return _byName.TryGetValue(name, out CheckpointTensor tensor) ? tensor : null;
        }

        private void Plan(VoxCpm2PlannedTensor read)
        {
            if (!_planned.Add(read.Name))
            {
                throw new InvalidOperationException("The VoxCPM2 layout names " + read.Name + " twice.");
            }

            if (read.Source.DataType != CheckpointDataType.I32 && read.Source.DataType != CheckpointDataType.I64)
            {
                _types.Add(CheckpointDataTypes.GetName(read.Source.DataType));
            }

            _reads.Add(read);
        }

        private void Claim(string name, bool read)
        {
            if (_consumed.Contains(name) || _skipped.Contains(name))
            {
                throw new InvalidOperationException("The VoxCPM2 layout claims the tensor " + name + " twice.");
            }

            (read ? _consumed : _skipped).Add(name);
        }

        private void RequireFloat(CheckpointTensor tensor, IReadOnlyList<long> shape)
        {
            if (!IsFloat(tensor.DataType))
            {
                throw new CheckpointFormatException("The tensor \"" + tensor.Name + "\" in " + _source + " is " +
                    tensor.DataType + "; the VoxCPM2 export reads BF16, F16 and F32 weights.");
            }

            if (!SnacTensor.SameShape(tensor.Shape, shape))
            {
                throw new CheckpointFormatException("The tensor \"" + tensor.Name + "\" in " + _source + " is " +
                    SnacTensor.Describe(tensor.Shape) + ", where " + _model + " has " + SnacTensor.Describe(shape) +
                    ".");
            }
        }
    }
}
