namespace SpeechModelTester.ModelRunning;

/// <summary>
/// The names of the speech models this library has (or will have) a synthesizer for, and the names of the
/// parts each one is handed.
/// </summary>
/// <remarks>
/// These are the same strings SpeechModelTester.ModelManagement uses for its catalogue and its component
/// roles. The two libraries do not reference each other - the application is the seam between them, as it
/// is between the two packages - so the strings are written down on both sides, and a test of the
/// application checks that they agree.
/// </remarks>
public static class KnownSpeechModels
{
    /// <summary>Maya1.</summary>
    public const string Maya1 = "maya1";

    /// <summary>Qwen3-TTS 1.7B VoiceDesign.</summary>
    public const string Qwen3TtsVoiceDesign = "qwen3-tts-voicedesign";

    /// <summary>VoxCPM2.</summary>
    public const string VoxCpm2 = "voxcpm2";

    /// <summary>The role of the publisher's speech model, as published.</summary>
    public const string SpeechModelRole = "speech-model";

    /// <summary>The role of a separate audio codec, as published.</summary>
    public const string AudioCodecRole = "audio-codec";

    /// <summary>The role of the speech model converted to GGUF (for Qwen3-TTS, a talker and a projector).</summary>
    public const string SpeechModelGgufRole = "speech-model-gguf";

    /// <summary>The role of the speech model exported to ONNX (VoxCPM2's graphs and descriptor).</summary>
    public const string SpeechModelOnnxRole = "speech-model-onnx";

    /// <summary>The role of the audio codec exported to ONNX.</summary>
    public const string AudioCodecOnnxRole = "audio-codec-onnx";

    /// <summary>
    /// What one GENERATED token is for a model - each model's own unit, which ModelRunner's statistics and the
    /// max_new_tokens and min_new_tokens overrides count in.
    /// </summary>
    /// <param name="modelName">The model's name.</param>
    /// <returns>For example "one 0.16 s patch (4 latent frames)", or <see langword="null"/> for a model not known here.</returns>
    public static string DescribeToken(string modelName)
    {
        switch (modelName)
        {
            case Maya1:
                return "one SNAC code (7 make one 85.3 ms frame)";
            case Qwen3TtsVoiceDesign:
                return "one talker code, which is one 80 ms frame";
            case VoxCpm2:
                return "one 0.16 s patch (4 latent frames of 40 ms)";
            default:
                return null;
        }
    }
}
