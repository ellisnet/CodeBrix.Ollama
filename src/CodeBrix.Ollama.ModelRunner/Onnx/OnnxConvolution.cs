using System;
using System.Buffers;
using System.Collections.Generic;
using System.Globalization;
using System.Threading;
using System.Threading.Tasks;

namespace CodeBrix.Ollama.ModelRunner;

/// <summary>
/// Runs one convolution node, <c>Conv</c> or <c>ConvTranspose</c>: decides which path computes it, cuts the
/// work into pieces and spreads them over the threads.
/// </summary>
/// <remarks>
/// <para>
/// A depthwise <c>Conv</c> at a stride of one goes to <see cref="OnnxDepthwiseConvolution"/>. Everything else
/// - an ordinary or grouped <c>Conv</c>, a strided one, and every <c>ConvTranspose</c> - is a set of matrix
/// multiplies, one per phase (see <see cref="OnnxConvolutionPhase"/>), done by
/// <see cref="OnnxConvolutionGemm"/>.
/// </para>
/// <para>
/// A PIECE IS ONE RUN OF OUTPUT POSITIONS OF ONE PHASE OF ONE GROUP OF ONE BATCH ENTRY, and every output
/// element belongs to exactly one piece, so the pieces can run in any order on any thread and nothing is
/// written twice or added from two places. When there are too few such runs to keep every thread busy - a
/// short input through a wide layer - the output channels are divided between pieces as well. Each thread
/// takes the next piece as it finishes the last, and owns one panel for the whole node, rented from the shared
/// pool and given back when the node is done.
/// </para>
/// </remarks>
internal static class OnnxConvolution
{
    /// <summary>The fewest output channels a piece is given when the channels are divided between pieces.</summary>
    internal const int MinimumRowsPerPiece = 16;

    /// <summary>
    /// Reads a node's attributes and, when its weight is a constant, lays the weight out for the arithmetic and
    /// takes it into the node's state.
    /// </summary>
    /// <param name="context">The node as the file has it.</param>
    /// <param name="transposed">Whether the node is <c>ConvTranspose</c>.</param>
    /// <returns>
    /// An <see cref="OnnxConvolutionWeight"/> when the weight is a constant, otherwise the
    /// <see cref="OnnxConvolutionSettings"/> the weight is laid out with on every run.
    /// </returns>
    /// <exception cref="ModelLoadException">The node asks for something this engine does not implement.</exception>
    internal static object Prepare(OnnxNodeLoadContext context, bool transposed)
    {
        OnnxConvolutionSettings settings = OnnxConvolutionSettings.Read(context, transposed);
        OnnxValue stored = context.Initializer(1);
        if (stored == null) return settings;

        if (stored.ElementType != OnnxElementType.Float)
        {
            throw context.Refuse(
                "its weight is " + OnnxTensor.Name(stored.ElementType) + ", and this engine computes "
                + settings.OpType + " in float");
        }

        OnnxConvolutionWeight weight = OnnxConvolutionWeight.Create(
            settings, stored.Floats, stored.Shape, reason => context.Refuse(reason));

        OnnxValue bias = context.Initializer(2);
        if (bias != null
            && (bias.ElementType != OnnxElementType.Float || bias.Rank != 1 || bias.Shape[0] != weight.OutputChannels))
        {
            throw context.Refuse(
                "its bias is " + bias + ", and its weight has "
                + weight.OutputChannels.ToString(CultureInfo.InvariantCulture)
                + " output channels; the bias is one float per output channel");
        }

        // The stored layout is let go once every node that reads it has been served. The depthwise path keeps
        // the stored elements themselves, which then stay in memory exactly once.
        context.FoldInput(1);
        return weight;
    }

    /// <summary>Runs a node prepared by <see cref="Prepare"/>.</summary>
    /// <param name="context">The node being run.</param>
    /// <exception cref="InferenceException">The tensors it is given do not fit the node or each other.</exception>
    internal static void Run(OnnxOperatorContext context)
    {
        OnnxValue input = context.RequireInput(0);
        OnnxConvolutionWeight weight = context.State as OnnxConvolutionWeight;
        OnnxConvolutionSettings settings = weight?.Settings ?? (OnnxConvolutionSettings)context.State;
        if (input.ElementType != OnnxElementType.Float)
        {
            throw context.Fail(
                "it convolves float tensors and its input is " + OnnxTensor.Name(input.ElementType) + ".");
        }

        if (weight == null)
        {
            OnnxValue computed = context.RequireInput(1);
            if (computed.ElementType != OnnxElementType.Float)
            {
                throw context.Fail(
                    "it convolves float tensors and its weight is " + OnnxTensor.Name(computed.ElementType) + ".");
            }

            weight = OnnxConvolutionWeight.Create(
                settings, computed.Floats, computed.Shape, reason => context.Fail(reason + "."));
        }

        if (input.Rank != 3)
        {
            throw context.Fail(
                "its input is " + OnnxShape.Describe(input.Shape) + ", and the one-dimensional " + settings.OpType
                + " takes [N, C, L].");
        }

        if (input.Shape[1] != weight.InputChannels)
        {
            throw context.Fail(
                "its input " + OnnxShape.Describe(input.Shape) + " has "
                + input.Shape[1].ToString(CultureInfo.InvariantCulture)
                + " channels, and its weight and group expect "
                + weight.InputChannels.ToString(CultureInfo.InvariantCulture) + ".");
        }

        OnnxValue bias = context.Input(2);
        if (bias != null
            && (bias.ElementType != OnnxElementType.Float || bias.Rank != 1 || bias.Shape[0] != weight.OutputChannels))
        {
            throw context.Fail(
                "its bias is " + bias + ", and its weight has "
                + weight.OutputChannels.ToString(CultureInfo.InvariantCulture)
                + " output channels; the bias is one float per output channel.");
        }

        int length = (int)input.Shape[2];
        long outputLength = weight.OutputLength(length);
        if (outputLength < 0)
        {
            throw context.Fail(
                "its input " + OnnxShape.Describe(input.Shape)
                + " is too short for its kernel, stride and padding to give an output at all.");
        }

        OnnxValue result = context.AllocateOutput(
            0, OnnxElementType.Float, new long[] { input.Shape[0], weight.OutputChannels, outputLength });
        if (result.Count == 0) return;

        Compute(new OnnxConvolutionJob(
            input.Floats, weight, bias?.Floats, result.Floats, (int)input.Shape[0], length, (int)outputLength,
            context.Settings.Kernel, context.Settings.Threads, OnnxConvolutionGemm.DefaultColumnVectors));
    }

    /// <summary>Computes the whole node.</summary>
    /// <param name="job">The run.</param>
    internal static void Compute(OnnxConvolutionJob job)
    {
        OnnxConvolutionWeight weight = job.Weight;
        if (weight.Direct != null)
        {
            OnnxDepthwiseConvolution.Run(job);
            return;
        }

        int outputLength = job.OutputLength;
        int perGroup = weight.OutputPerGroup;
        if (weight.FillsBias)
        {
            // Positions no tap reaches are the bias alone; the phases then overwrite every position they do
            // reach.
            for (int batch = 0; batch < job.Batch; batch++)
            {
                for (int group = 0; group < weight.Settings.Group; group++)
                {
                    int output = ((batch * weight.OutputChannels) + (group * perGroup)) * outputLength;
                    OnnxConvolutionGemm.Fill(job, output, 1, outputLength, 0, perGroup, group * perGroup);
                }
            }
        }

        int columns = OnnxConvolutionGemm.Columns(job.Kind, job.ColumnVectors);
        int block = OnnxConvolutionGemm.ColumnBlock(columns);
        List<(int Phase, int First, int End)> runs = new List<(int Phase, int First, int End)>();
        long work = 0;
        for (int p = 0; p < weight.Phases.Length; p++)
        {
            OnnxConvolutionPhase phase = weight.Phases[p];
            int first = phase.FirstColumn;
            int end = phase.ColumnEnd(outputLength);
            for (int at = first; at < end; at += block)
            {
                runs.Add((p, at, Math.Min(end, at + block)));
            }

            if (end > first) work += (long)(end - first) * phase.Reduction;
        }

        int groups = weight.Settings.Group;
        long units = (long)job.Batch * groups * runs.Count;
        if (units == 0 || weight.RowBlocks == 0) return;

        work *= (long)job.Batch * weight.OutputChannels;
        int threads = work >= OnnxGemm.ParallelThreshold ? job.Threads : 1;

        // Too few runs to keep the threads busy: divide the output channels between pieces too, a whole
        // number of the multiply's row blocks each, and never so few that gathering the input for them costs
        // more than multiplying it.
        int rowPieces = 1;
        if (threads > 1 && units < threads * 3L)
        {
            int most = Math.Max(1, perGroup / MinimumRowsPerPiece);
            rowPieces = (int)Math.Clamp((threads * 3L + units - 1) / units, 1, Math.Min(most, weight.RowBlocks));
        }

        int blocksPerPiece = (weight.RowBlocks + rowPieces - 1) / rowPieces;
        rowPieces = (weight.RowBlocks + blocksPerPiece - 1) / blocksPerPiece;
        long pieces = units * rowPieces;
        if (pieces > int.MaxValue)
        {
            throw new InferenceException(
                weight.Settings.OpType + ": the node is cut into more pieces than this engine can count.");
        }

        int count = (int)pieces;
        int panelLength = OnnxConvolutionGemm.PanelLength(columns);
        int workers = (int)Math.Min(threads, count);
        if (workers <= 1)
        {
            float[] panel = ArrayPool<float>.Shared.Rent(panelLength);
            try
            {
                for (int i = 0; i < count; i++) Piece(job, runs, rowPieces, blocksPerPiece, i, panel);
            }
            finally
            {
                ArrayPool<float>.Shared.Return(panel);
            }

            return;
        }

        int next = -1;
        Parallel.For(0, workers, new ParallelOptions { MaxDegreeOfParallelism = workers }, _ =>
        {
            float[] panel = ArrayPool<float>.Shared.Rent(panelLength);
            try
            {
                int i;
                while ((i = Interlocked.Increment(ref next)) < count)
                {
                    Piece(job, runs, rowPieces, blocksPerPiece, i, panel);
                }
            }
            finally
            {
                ArrayPool<float>.Shared.Return(panel);
            }
        });
    }

    private static void Piece(
        OnnxConvolutionJob job, List<(int Phase, int First, int End)> runs, int rowPieces, int blocksPerPiece,
        int index, float[] panel)
    {
        OnnxConvolutionWeight weight = job.Weight;

        // The row piece varies fastest, so the pieces that share a run of the input are taken close together
        // in time and find it still in the cache.
        int rowPiece = index % rowPieces;
        index /= rowPieces;
        int run = index % runs.Count;
        index /= runs.Count;
        int group = index % weight.Settings.Group;
        int batch = index / weight.Settings.Group;

        int firstRow = rowPiece * blocksPerPiece * OnnxConvolutionGemm.Rows;
        int endRow = Math.Min(weight.OutputPerGroup, firstRow + (blocksPerPiece * OnnxConvolutionGemm.Rows));
        if (firstRow >= endRow) return;

        (int phase, int first, int end) = runs[run];
        OnnxConvolutionGemm.Piece(
            job, batch, group, weight.Phases[phase], first, end, firstRow, endRow, panel);
    }
}
