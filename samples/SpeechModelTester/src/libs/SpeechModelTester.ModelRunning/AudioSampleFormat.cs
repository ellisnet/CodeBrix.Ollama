namespace SpeechModelTester.ModelRunning;

/// <summary>How the samples of a WAV file are stored.</summary>
/// <remarks>
/// This is the application's own vocabulary, mapped onto ModelRunner's WAV writer's sample format inside
/// the writer, so that nothing above this library names a ModelRunner type.
/// </remarks>
public enum AudioSampleFormat
{
    /// <summary>16-bit signed integer PCM, which every player reads. The default.</summary>
    Pcm16 = 0,

    /// <summary>32-bit IEEE floating point, which keeps the model's samples exactly as they came.</summary>
    Float32 = 1
}
