namespace CodeBrix.Ollama.ModelManager;

/// <summary>
/// How a model is turned into ONNX, or how a route is selected automatically.
/// </summary>
public enum ExportRoute
{
    /// <summary>
    /// Choose a route from what the model actually holds: a bundle that already ships <c>.onnx</c> files
    /// takes <see cref="PublisherOnnx"/>, a checkpoint whose <c>config.json</c> names the MuseCoco
    /// <c>BertForAttributModel</c> architecture takes <see cref="MuseCocoText"/>, a checkpoint whose
    /// <c>config.json</c> names an architecture the ONNX Runtime GenAI model builder writes takes
    /// <see cref="GenAiBuilder"/>, and anything else takes <see cref="Optimum"/>. The MuseCoco music
    /// checkpoint is never chosen automatically; ask for <see cref="MuseCocoMusic"/> by name, and the same
    /// goes for <see cref="SnacDecoder"/> and <see cref="VoxCpm2"/>. This is the default.
    /// </summary>
    Auto = 0,

    /// <summary>
    /// A PASS-THROUGH of the <c>.onnx</c> files the publisher already shipped, with the files that go
    /// with them. Nothing is converted and no Python is needed or started: the store is content
    /// addressed, so the derived bundle names the blobs the source bundle already holds.
    /// </summary>
    PublisherOnnx = 1,

    /// <summary>
    /// The ONNX Runtime GenAI model builder (<c>onnxruntime_genai.models.builder</c>), which writes a
    /// <c>model.onnx</c> and the <c>genai_config.json</c> beside it for the transformer architectures it
    /// supports. It needs Python with <c>onnxruntime_genai</c>, <c>torch</c>, <c>transformers</c> and
    /// <c>onnx</c> installed.
    /// </summary>
    GenAiBuilder = 2,

    /// <summary>
    /// Hugging Face Optimum's ONNX exporter (<c>optimum.exporters.onnx.main_export</c>), which traces the
    /// model's own Python code. It is slower and more general than the builder, and is the fallback for a
    /// model the builder does not write. It needs Python with <c>optimum</c>, <c>onnx</c>, <c>torch</c>
    /// and <c>transformers</c> installed.
    /// </summary>
    Optimum = 3,

    /// <summary>
    /// Export a MuseCoco causal linear-attention music checkpoint to an FP32 recurrent ONNX
    /// bundle, including its attribute schema and REMIGEN2 vocabulary. Requires Python with
    /// torch, numpy and onnx. Does not execute publisher code. Quantize the result separately
    /// with <see cref="IModelStore.ReduceOnnxAsync"/>.
    /// </summary>
    MuseCocoMusic = 4,

    /// <summary>
    /// Export MuseCoco's fine-tuned <c>BertForAttributModel</c>, including its sixty custom
    /// classifiers, attribute schema and WordPiece tokenizer, to an FP32 ONNX bundle.
    /// Requires Python with torch, numpy and onnx; does not execute publisher code.
    /// </summary>
    MuseCocoText = 5,

    /// <summary>
    /// This library's own MANAGED exporter for the DECODER of a SNAC neural audio codec checkpoint, as its
    /// publisher ships it: a <c>config.json</c> and a <c>pytorch_model.bin</c> (or a <c>model.safetensors</c>)
    /// at the bundle root. It writes an FP32 graph from quantized codes to a waveform,
    /// <c>snac_decoder.onnx</c>, with its weights inside it, and the <c>snac_decoder.json</c> that describes
    /// its inputs, its output and its provenance. NO PYTHON IS NEEDED OR STARTED and no publisher code runs:
    /// the checkpoint is read by this library's restricted reader and every tensor in it is accounted for. The
    /// encoder is not exported, and a model with a local attention layer is refused. Auto never chooses it:
    /// name it.
    /// </summary>
    SnacDecoder = 6,

    /// <summary>
    /// This library's own MANAGED exporter for OpenBMB's VoxCPM2 text-to-speech model, as its publisher ships it:
    /// <c>config.json</c>, <c>model.safetensors</c>, <c>audiovae.pth</c> and the tokenizer files at the bundle
    /// root. It writes the seven graphs a runner drives - the text embedding, the text-semantic language model,
    /// the residual acoustic language model, the local encoder, the local diffusion transformer, the small heads
    /// between them and the audio VAE decoder - each with its weights in a side file beside it, the
    /// <c>voxcpm2.json</c> that describes every graph, constant and step of the generation loop, and copies of
    /// <c>tokenizer.json</c>, <c>tokenizer_config.json</c> and <c>special_tokens_map.json</c>. NO PYTHON IS
    /// NEEDED OR STARTED and no publisher code runs - <c>tokenization_voxcpm2.py</c> is neither copied nor read:
    /// the safetensors file and the zip pickle are read by this library's own restricted readers and every
    /// tensor in them is accounted for. <see cref="ExportOptions.Precision"/> <c>int8</c> stores the linear
    /// layers of the four transformer stacks as 8-bit block-quantized <c>MatMulNBits</c> weights and everything
    /// else in single precision, which is the size that runs in a few gigabytes; <c>fp32</c> keeps every
    /// weight in single precision. The audio VAE's encoder, which only voice cloning needs, is not exported.
    /// Auto never chooses it: name it.
    /// </summary>
    VoxCpm2 = 7
}
