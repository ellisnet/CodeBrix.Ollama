namespace SpeechModelTester.ModelManagement;

/// <summary>
/// The names of the parts a speech model is made of. A pinned repository carries one, and so does every
/// model the one-time setup derives from it, so that the runner finds each file it needs by what it is
/// rather than by where it came from.
/// </summary>
/// <remarks>
/// The same strings reach the runner as plain text, because the two libraries of this sample do not
/// reference each other; the application is the seam between them, exactly as it is between the two
/// packages.
/// </remarks>
public static class ComponentRoles
{
    /// <summary>
    /// The publisher's speech model: the network that turns text and a voice description into audio
    /// tokens or audio, as the publisher wrote it.
    /// </summary>
    public const string SpeechModel = "speech-model";

    /// <summary>
    /// A separate audio codec the speech model's tokens are decoded with, as its publisher wrote it - for
    /// example the SNAC decoder Maya1 writes codes for.
    /// </summary>
    public const string AudioCodec = "audio-codec";

    /// <summary>
    /// The speech model converted to GGUF by the one-time setup, for the native engine to run. For Qwen3-TTS
    /// this one stored model is TWO files: the talker (its weights file) and a projector (the code predictor
    /// and the code2wav decoder).
    /// </summary>
    public const string SpeechModelGguf = "speech-model-gguf";

    /// <summary>
    /// The speech model exported to ONNX by the one-time setup, for the managed interpreter to run - for
    /// VoxCPM2, its seven graphs, <c>voxcpm2.json</c> and its tokenizer files.
    /// </summary>
    public const string SpeechModelOnnx = "speech-model-onnx";

    /// <summary>The audio codec exported to ONNX by the one-time setup, for the managed interpreter to run.</summary>
    public const string AudioCodecOnnx = "audio-codec-onnx";
}
