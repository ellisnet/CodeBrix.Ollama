using System;
using System.Collections.Generic;
using System.Globalization;
using System.Text;

namespace CodeBrix.Ollama.ModelManager;

/// <summary>
/// Every tensor of a SNAC checkpoint, accounted for against the model's layout before a value is read: which
/// tensors the decoder is built from, which belong to the encoder or to a quantizer's <c>in_proj</c> and are
/// left behind on purpose, and how the file names its weight-normalized layers.
/// </summary>
/// <remarks>
/// <para>
/// NOTHING IS LEFT OVER. A tensor the layout does not name is refused rather than dropped, because a file that
/// holds one is not the model its configuration describes, and a decoder exported from it would be wrong in a
/// way nothing downstream could see. Every tensor the decoder reads must be present, single precision and
/// exactly the shape the layout gives it. A tensor that decoding leaves behind may be missing - a file without
/// its encoder still decodes - but one that is present is held to the same name and shape rules, so that it is
/// recognised rather than merely ignored.
/// </para>
/// <para>
/// A weight-normalized layer is named in one of the two ways <see cref="SnacWeightNorm"/> describes, and each
/// layer is read in whichever way the file names it. A layer named BOTH ways, or with one half of a pair and
/// not the other, is refused: which of the two the framework would load is not something to guess at.
/// </para>
/// </remarks>
internal sealed class SnacCheckpointPlan
{
    /// <summary>How many unrecognised tensor names a refusal lists before it says how many more there are.</summary>
    internal const int NamesListed = 8;

    private SnacCheckpointPlan(IReadOnlyList<SnacPlannedTensor> reads, IReadOnlyList<string> consumed,
        IReadOnlyList<string> skipped, string weightNormNaming)
    {
        Reads = reads;
        Consumed = consumed;
        Skipped = skipped;
        WeightNormNaming = weightNormNaming;
    }

    /// <summary>The tensors of the plain decoder state dictionary, in the order the decoder runs them.</summary>
    internal IReadOnlyList<SnacPlannedTensor> Reads { get; }

    /// <summary>The checkpoint names decoding reads, in the order the checkpoint holds them.</summary>
    internal IReadOnlyList<string> Consumed { get; }

    /// <summary>The checkpoint names decoding leaves behind on purpose, in the order the checkpoint holds them.</summary>
    internal IReadOnlyList<string> Skipped { get; }

    /// <summary>
    /// How the file names its weight-normalized layers: <see cref="SnacWeightNorm.ParametrizationNaming"/>,
    /// <see cref="SnacWeightNorm.LegacyNaming"/>, or <c>mixed</c> when it uses each for some layer.
    /// </summary>
    internal string WeightNormNaming { get; }

    /// <summary>
    /// Accounts for every tensor a checkpoint declares.
    /// </summary>
    /// <param name="tensors">The tensors, as the checkpoint reader lists them.</param>
    /// <param name="layout">The model the configuration describes.</param>
    /// <param name="source">The checkpoint, for the messages.</param>
    /// <returns>The plan.</returns>
    /// <exception cref="CheckpointFormatException">
    /// A tensor the decoder needs is missing, is not single precision or has another shape; a tensor is named
    /// that the layout does not have; or a weight-normalized layer is named in a way that cannot be read.
    /// </exception>
    internal static SnacCheckpointPlan Create(IReadOnlyList<CheckpointTensor> tensors, SnacDecoderLayout layout,
        string source)
    {
        if (tensors == null)
        {
            throw new ArgumentNullException(nameof(tensors));
        }

        if (layout == null)
        {
            throw new ArgumentNullException(nameof(layout));
        }

        var planner = new Planner(tensors, source);
        foreach (SnacQuantizerLayout quantizer in layout.Quantizers)
        {
            planner.Plain(quantizer.CodebookName, quantizer.CodebookShape, true);
        }

        foreach (SnacConvLayout conv in layout.DecodeConvs)
        {
            planner.Conv(conv, true);
        }

        foreach (SnacSnakeLayout snake in layout.DecodeSnakes)
        {
            planner.Plain(snake.AlphaName, snake.AlphaShape, true);
        }

        foreach (SnacConvLayout conv in layout.SkippedConvs)
        {
            planner.Conv(conv, false);
        }

        foreach (SnacSnakeLayout snake in layout.EncoderSnakes)
        {
            planner.Plain(snake.AlphaName, snake.AlphaShape, false);
        }

        return planner.Finish();
    }

    /// <summary>
    /// The bookkeeping of one plan: which checkpoint names have been claimed, and for what.
    /// </summary>
    private sealed class Planner
    {
        private readonly IReadOnlyList<CheckpointTensor> _tensors;
        private readonly Dictionary<string, CheckpointTensor> _byName;
        private readonly HashSet<string> _consumed = new HashSet<string>(StringComparer.Ordinal);
        private readonly HashSet<string> _skipped = new HashSet<string>(StringComparer.Ordinal);
        private readonly HashSet<string> _planned = new HashSet<string>(StringComparer.Ordinal);
        private readonly List<SnacPlannedTensor> _reads = new List<SnacPlannedTensor>();
        private readonly SortedSet<string> _namings = new SortedSet<string>(StringComparer.Ordinal);
        private readonly string _source;

        internal Planner(IReadOnlyList<CheckpointTensor> tensors, string source)
        {
            _tensors = tensors;
            _source = source;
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

        internal void Plain(string name, IReadOnlyList<long> shape, bool decode)
        {
            if (!_byName.TryGetValue(name, out CheckpointTensor tensor))
            {
                if (decode)
                {
                    throw new CheckpointFormatException("The checkpoint " + _source + " has no tensor \"" + name +
                        "\", which the SNAC decoder is built from.");
                }

                return;
            }

            RequireTensor(tensor, shape);
            Claim(tensor.Name, decode);
            if (decode)
            {
                Plan(new SnacPlannedTensor(name, shape, tensor, null));
            }
        }

        internal void Conv(SnacConvLayout conv, bool decode)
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
                if (decode)
                {
                    throw new CheckpointFormatException("The checkpoint " + _source + " has no weight for the " +
                        "layer " + conv.Module + ", which the SNAC decoder is built from: it holds neither " +
                        conv.Module + SnacWeightNorm.ParametrizationMagnitudeSuffix + " and " +
                        conv.Module + SnacWeightNorm.ParametrizationDirectionSuffix + " nor " +
                        conv.Module + SnacWeightNorm.LegacyMagnitudeSuffix + " and " +
                        conv.Module + SnacWeightNorm.LegacyDirectionSuffix + ".");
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
                throw new CheckpointFormatException("The checkpoint " + _source + " holds \"" + present + "\" " +
                    "but not the other half of the weight-normalized layer " + conv.Module + ".");
            }

            RequireTensor(magnitude, conv.MagnitudeShape);
            RequireTensor(direction, conv.WeightShape);
            Claim(magnitude.Name, decode);
            Claim(direction.Name, decode);
            _namings.Add(legacy ? SnacWeightNorm.LegacyNaming : SnacWeightNorm.ParametrizationNaming);
            if (decode)
            {
                Plan(new SnacPlannedTensor(conv.WeightName, conv.WeightShape, direction, magnitude));
            }

            if (!conv.HasBias)
            {
                return;
            }

            long[] biasShape = { conv.OutChannels };
            if (bias == null)
            {
                if (decode)
                {
                    throw new CheckpointFormatException("The checkpoint " + _source + " has no tensor \"" +
                        conv.BiasName + "\", which the SNAC decoder is built from.");
                }

                return;
            }

            RequireTensor(bias, biasShape);
            Claim(bias.Name, decode);
            if (decode)
            {
                Plan(new SnacPlannedTensor(conv.BiasName, biasShape, bias, null));
            }
        }

        internal SnacCheckpointPlan Finish()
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
                    .Append(" that a SNAC model with this configuration does not have, so it is not a checkpoint ")
                    .Append("this export recognises: ");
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
            return new SnacCheckpointPlan(_reads, consumed, skipped, naming);
        }

        private CheckpointTensor Find(string name)
        {
            return _byName.TryGetValue(name, out CheckpointTensor tensor) ? tensor : null;
        }

        private void Plan(SnacPlannedTensor read)
        {
            if (!_planned.Add(read.Name))
            {
                throw new InvalidOperationException("The SNAC layout names " + read.Name + " twice.");
            }

            _reads.Add(read);
        }

        private void Claim(string name, bool decode)
        {
            if (_consumed.Contains(name) || _skipped.Contains(name))
            {
                throw new InvalidOperationException("The SNAC layout claims the tensor " + name + " twice.");
            }

            (decode ? _consumed : _skipped).Add(name);
        }

        private void RequireTensor(CheckpointTensor tensor, IReadOnlyList<long> shape)
        {
            if (tensor.DataType != CheckpointDataType.F32)
            {
                throw new CheckpointFormatException("The tensor \"" + tensor.Name + "\" in " + _source + " is " +
                    tensor.DataType + "; the SNAC export reads single-precision (F32) checkpoints only.");
            }

            if (!SnacTensor.SameShape(tensor.Shape, shape))
            {
                throw new CheckpointFormatException("The tensor \"" + tensor.Name + "\" in " + _source + " is " +
                    SnacTensor.Describe(tensor.Shape) + ", where a SNAC model with this configuration has " +
                    SnacTensor.Describe(shape) + ".");
            }
        }
    }
}
