using System.Globalization;

namespace CodeBrix.Ollama.ModelManager;

/// <summary>
/// How the exported VoxCPM2 graphs store the linear layers of the four transformer stacks.
/// </summary>
internal enum VoxCpm2LinearFormat
{
    /// <summary>Single precision: <c>MatMul</c> against a <c>[in, out]</c> float initializer.</summary>
    Float32 = 0,

    /// <summary>
    /// Eight-bit symmetric block quantization: <c>MatMulNBits</c> with blocks of 32 and no stored zero point; see
    /// <see cref="VoxCpm2BlockQuantizer"/>.
    /// </summary>
    Int8 = 1
}

/// <summary>
/// The file, input and output names of the exported VoxCPM2 graphs - the names <c>voxcpm2.json</c> lists and a
/// runner binds to - in one place, so that the builders and the metadata cannot drift apart.
/// </summary>
internal static class VoxCpm2GraphNames
{
    internal const string TextEmbeddingFile = "voxcpm2_text_embedding.onnx";
    internal const string BaseLmFile = "voxcpm2_base_lm.onnx";
    internal const string ResidualLmFile = "voxcpm2_residual_lm.onnx";
    internal const string LocalEncoderFile = "voxcpm2_local_encoder.onnx";
    internal const string LocalDitFile = "voxcpm2_local_dit.onnx";
    internal const string HeadsFile = "voxcpm2_heads.onnx";
    internal const string AudioVaeDecoderFile = "voxcpm2_audio_vae_decoder.onnx";

    internal const string InputIds = "input_ids";
    internal const string InputsEmbeds = "inputs_embeds";
    internal const string HiddenStates = "hidden_states";
    internal const string FsqHiddenStates = "fsq_hidden_states";
    internal const string LmHiddenStates = "lm_hidden_states";
    internal const string AudioEmbeds = "audio_embeds";
    internal const string AudioFeatures = "audio_features";
    internal const string DitX = "x";
    internal const string DitMu = "mu";
    internal const string DitT = "t";
    internal const string DitCond = "cond";
    internal const string Velocity = "velocity";
    internal const string LmHidden = "lm_hidden";
    internal const string ResidualHidden = "residual_hidden";
    internal const string DitMuOutput = "dit_mu";
    internal const string StopLogits = "stop_logits";
    internal const string Latents = "latents";
    internal const string Audio = "audio";

    internal const string SequenceLength = "sequence_length";
    internal const string PastSequenceLength = "past_sequence_length";
    internal const string TotalSequenceLength = "total_sequence_length";
    internal const string Patches = "patches";
    internal const string Batch = "batch";
    internal const string LatentFrames = "latent_frames";

    /// <summary>The cached keys of one layer, as the step reads them.</summary>
    internal static string PastKey(int layer) =>
        "past_key_values." + layer.ToString(CultureInfo.InvariantCulture) + ".key";

    /// <summary>The cached values of one layer, as the step reads them.</summary>
    internal static string PastValue(int layer) =>
        "past_key_values." + layer.ToString(CultureInfo.InvariantCulture) + ".value";

    /// <summary>The keys of one layer after the step, cached and new together.</summary>
    internal static string PresentKey(int layer) => "present." + layer.ToString(CultureInfo.InvariantCulture) + ".key";

    /// <summary>The values of one layer after the step, cached and new together.</summary>
    internal static string PresentValue(int layer) =>
        "present." + layer.ToString(CultureInfo.InvariantCulture) + ".value";

    /// <summary>The symbolic length of the waveform: <c>samplesPerFrame*latent_frames</c>.</summary>
    internal static string AudioSamples(int samplesPerFrame) =>
        samplesPerFrame.ToString(CultureInfo.InvariantCulture) + "*" + LatentFrames;
}
