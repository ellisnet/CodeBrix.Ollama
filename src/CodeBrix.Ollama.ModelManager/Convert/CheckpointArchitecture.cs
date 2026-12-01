namespace CodeBrix.Ollama.ModelManager;

/// <summary>
/// The model architecture a conversion reads a checkpoint as.
/// </summary>
public enum CheckpointArchitecture
{
    /// <summary>Decide from the checkpoint's <c>config.json</c>.</summary>
    Auto = 0,

    /// <summary>
    /// The Llama family: the architecture the great majority of published decoder-only checkpoints declare,
    /// whatever the model is called.
    /// </summary>
    Llama = 1,

    /// <summary>
    /// Qwen3-TTS (<c>Qwen3TTSForConditionalGeneration</c>): the talker, its code predictor and its speech tokenizer,
    /// written as the two files the inference engine's Qwen3-TTS support loads - a <c>qwen3tts</c> backbone and a
    /// projector holding the code predictor, the audio decoder and, for the Base variant, the speaker encoder.
    /// </summary>
    Qwen3Tts = 2
}
