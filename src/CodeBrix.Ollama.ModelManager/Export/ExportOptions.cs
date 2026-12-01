namespace CodeBrix.Ollama.ModelManager;

/// <summary>
/// What an export to ONNX is asked to do: which route to take, at what precision, what to call the
/// bundle it writes, and whether it may replace one that is already there.
/// </summary>
/// <remarks>
/// Every property has a value that is safe when nothing is said, so an instance built with an object
/// initializer that sets only what it cares about is always usable.
/// </remarks>
public sealed class ExportOptions
{
    private string _precision = DefaultPrecision;

    /// <summary>The precision an export runs at when the caller names none.</summary>
    public const string DefaultPrecision = "fp32";

    /// <summary>
    /// Which route the export takes. The default is <see cref="ExportRoute.Auto"/>, which decides from
    /// what the model holds.
    /// </summary>
    public ExportRoute Route { get; set; } = ExportRoute.Auto;

    /// <summary>
    /// The precision of the exported graph, as the tool spells it: <c>fp32</c> (the default),
    /// <c>fp16</c>, <c>bf16</c>, <c>int8</c> or <c>int4</c> for the GenAI builder. Never
    /// <see langword="null"/>: an unset value reads as <see cref="DefaultPrecision"/>.
    /// </summary>
    /// <remarks>
    /// It is passed to the tool verbatim and the TOOL decides what it accepts; a value it does not know
    /// fails the export with what the tool said. The Optimum route IGNORES it and exports at the
    /// checkpoint's own precision - what was asked for is still recorded in the bundle's provenance, so
    /// that a bundle never claims a precision that was not applied to it. The two MuseCoco routes and
    /// <see cref="ExportRoute.SnacDecoder"/> write single precision only, and refuse any other value with an
    /// <see cref="System.ArgumentException"/> before they read anything. <see cref="ExportRoute.VoxCpm2"/> takes
    /// <c>int8</c> - the transformer stacks' linear layers as 8-bit block-quantized weights, everything else
    /// single precision - or <c>fp32</c>, and refuses anything else the same way.
    /// </remarks>
    public string Precision
    {
        get { return _precision; }
        set { _precision = string.IsNullOrWhiteSpace(value) ? DefaultPrecision : value.Trim(); }
    }

    /// <summary>
    /// The name to store the exported bundle under, or <see langword="null"/> for the default: the
    /// source name with its tag replaced by <c>onnx</c>.
    /// </summary>
    public string OutputName { get; set; }

    /// <summary>
    /// Whether a bundle already stored under the output name is replaced. The default is
    /// <see langword="false"/>, which fails the export instead and names the option.
    /// </summary>
    public bool Overwrite { get; set; }

    /// <summary>
    /// Whether the export may run Python code that the MODEL's publisher ships - a custom tokenizer or
    /// configuration class in the checkpoint's own <c>.py</c> files. The default is
    /// <see langword="false"/>.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Some checkpoints cannot be read at all without it: the tooling refuses to load a tokenizer whose
    /// class is defined in the repository rather than in the transformers library. Setting it to
    /// <see langword="true"/> tells the tooling to import that file, which RUNS THE PUBLISHER'S OWN
    /// PYTHON in this process, with everything that implies. Set it only for a model whose files you
    /// have looked at.
    /// </para>
    /// <para>
    /// It reaches the GenAI builder as its <c>hf_remote</c> extra option and Optimum as its
    /// <c>trust_remote_code</c> argument, and the <see cref="ExportRoute.PublisherOnnx"/>,
    /// <see cref="ExportRoute.SnacDecoder"/> and <see cref="ExportRoute.VoxCpm2"/> routes ignore it, because they
    /// run no Python at all.
    /// </para>
    /// </remarks>
    public bool AllowRemoteCode { get; set; }

    /// <summary>
    /// Whether the GenAI builder and Optimum routes may run with a transformers release older than the
    /// one that fixes CVE-2026-9856 (5.10). The default is <see langword="false"/>, which refuses the
    /// export with a <see cref="PythonModuleTooOldException"/> that names the upgrade.
    /// </summary>
    /// <remarks>
    /// <para>
    /// It exists for one reason: the Optimum route's optimum-onnx package does not yet install beside
    /// transformers 5.x, so without it that route cannot run anywhere. Setting it to
    /// <see langword="true"/> ACCEPTS AN UNPATCHED TRANSFORMERS in this process, and with it any other
    /// hole that release carries. Set it only when the route cannot run otherwise, and stop setting it
    /// once the environment can be upgraded.
    /// </para>
    /// <para>
    /// What it does not change: the chat template names are still checked in .NET before any Python
    /// runs, which closes CVE-2026-9856 itself whatever transformers is installed; the torch and onnx
    /// floors still refuse; and <see cref="PythonSupport.Check"/> still reports transformers as below its
    /// floor. On transformers 5.10 or later it does nothing. The MuseCoco routes and
    /// <see cref="ExportRoute.PublisherOnnx"/> ignore it.
    /// </para>
    /// </remarks>
    public bool AllowUnpatchedTransformers { get; set; }
}
