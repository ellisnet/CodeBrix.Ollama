namespace CodeBrix.Ollama.ModelRunner;

/// <summary>
/// One input of an exported SNAC decoder graph, as <c>snac_decoder.json</c> describes it: a quantizer's codes,
/// or one decoder block's noise.
/// </summary>
internal sealed class SnacDecoderInput
{
    internal SnacDecoderInput(string name, bool isNoise, int index, long lengthPerT0, long minimum, long maximum)
    {
        Name = name;
        IsNoise = isNoise;
        Index = index;
        LengthPerT0 = lengthPerT0;
        Minimum = minimum;
        Maximum = maximum;
    }

    /// <summary>The graph input's name, for example <c>codes_0</c> or <c>noise_3</c>.</summary>
    internal string Name { get; }

    /// <summary>Whether this is a block's noise (single precision) rather than a quantizer's codes (64-bit integers).</summary>
    internal bool IsNoise { get; }

    /// <summary>The quantizer's number for codes, coarsest first; the decoder block's number for noise.</summary>
    internal int Index { get; }

    /// <summary>How many times the coarsest codes' length <c>T0</c> the input's time axis is.</summary>
    internal long LengthPerT0 { get; }

    /// <summary>The smallest code the input takes. Nought for noise.</summary>
    internal long Minimum { get; }

    /// <summary>The largest code the input takes: the codebook size less one. Nought for noise.</summary>
    internal long Maximum { get; }
}
