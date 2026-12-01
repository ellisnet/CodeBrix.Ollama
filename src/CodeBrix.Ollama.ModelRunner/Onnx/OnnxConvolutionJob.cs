namespace CodeBrix.Ollama.ModelRunner;

/// <summary>
/// One run of one convolution node: the tensors it reads and writes, their lengths, the weight, and how the
/// arithmetic is to be done.
/// </summary>
/// <remarks>
/// Every thread that takes a piece of the node reads this and nothing else, so it is built once per run and
/// never changed while the node is being computed.
/// </remarks>
internal sealed class OnnxConvolutionJob
{
    /// <summary>Creates a job.</summary>
    /// <param name="input">The input's elements, [N, C, L].</param>
    /// <param name="weight">The weight, laid out for the arithmetic.</param>
    /// <param name="bias">The bias, one per output channel, or <see langword="null"/> when there is none.</param>
    /// <param name="output">The output's elements, [N, M, outputLength], every one of which the job writes.</param>
    /// <param name="batch">N.</param>
    /// <param name="length">L, the input's length.</param>
    /// <param name="outputLength">The output's length.</param>
    /// <param name="kind">The arithmetic path.</param>
    /// <param name="threads">How many threads the work may be spread over.</param>
    /// <param name="columnVectors">
    /// How many vectors wide a tile of the multiply is on the vector path; see
    /// <see cref="OnnxConvolutionGemm.DefaultColumnVectors"/>.
    /// </param>
    internal OnnxConvolutionJob(
        float[] input, OnnxConvolutionWeight weight, float[] bias, float[] output, int batch, int length,
        int outputLength, OnnxKernelKind kind, int threads, int columnVectors)
    {
        Input = input;
        Weight = weight;
        Bias = bias;
        Output = output;
        Batch = batch;
        Length = length;
        OutputLength = outputLength;
        Kind = kind;
        Threads = threads < 1 ? 1 : threads;
        ColumnVectors = columnVectors;
    }

    /// <summary>The input's elements, [N, C, L].</summary>
    internal float[] Input { get; }

    /// <summary>The weight, laid out for the arithmetic.</summary>
    internal OnnxConvolutionWeight Weight { get; }

    /// <summary>The bias, one per output channel, or <see langword="null"/> when there is none.</summary>
    internal float[] Bias { get; }

    /// <summary>The output's elements, [N, M, OutputLength].</summary>
    internal float[] Output { get; }

    /// <summary>N.</summary>
    internal int Batch { get; }

    /// <summary>L, the input's length.</summary>
    internal int Length { get; }

    /// <summary>The output's length.</summary>
    internal int OutputLength { get; }

    /// <summary>The arithmetic path.</summary>
    internal OnnxKernelKind Kind { get; }

    /// <summary>How many threads the work may be spread over. Never below one.</summary>
    internal int Threads { get; }

    /// <summary>How many vectors wide a tile of the multiply is on the vector path.</summary>
    internal int ColumnVectors { get; }
}
