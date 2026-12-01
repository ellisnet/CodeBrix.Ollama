namespace CodeBrix.Ollama.ModelRunner;

/// <summary>
/// How a VoxCPM2 speech model is loaded and how its flow-matching sampler runs. Every property has a default
/// that is the publisher's own <c>VoxCPM.generate</c> default, so a caller that sets nothing synthesizes the way
/// the publisher's code does.
/// </summary>
/// <remarks>
/// The limits - how many patches one call may write, and how few it must - are not here: they are per request,
/// in <see cref="SpeechRequest.Options"/> (<see cref="SpeechGenerationOptions.MaxNewTokens"/> and
/// <see cref="SpeechGenerationOptions.MinNewTokens"/>, counted in patches of 0.16 s). The settings here hold for
/// every synthesis the loaded model makes.
/// </remarks>
public sealed class VoxCpm2Options
{
    /// <summary>
    /// The Euler steps of the flow-matching sampler for every patch. Default 10, the publisher's
    /// <c>inference_timesteps</c>. CFG-Zero* skips the first step, so ten steps run the diffusion transformer nine
    /// times a patch, and that is about nine tenths of the whole cost: fewer steps are proportionally faster and
    /// coarser. At least 1.
    /// </summary>
    public int InferenceTimesteps { get; set; } = VoxCpm2SpeechModel.DefaultInferenceTimesteps;

    /// <summary>
    /// The classifier-free guidance scale. Default 2.0, the publisher's <c>cfg_value</c>: higher follows the text
    /// and the voice description more closely. Finite and at least 0.
    /// </summary>
    public float CfgValue { get; set; } = VoxCpm2SpeechModel.DefaultCfgValue;

    /// <summary>
    /// Whether a synthesis that ran away - one that generated at least six patches per text token, which is what
    /// a run the stop head never ended looks like - is thrown away and run again with the next seed. Default
    /// <see langword="true"/>, the publisher's <c>retry_badcase</c>. <see cref="SpeechStatistics.Retries"/> says how
    /// many times it happened.
    /// </summary>
    public bool RetryBadCase { get; set; } = true;

    /// <summary>
    /// The most attempts a synthesis makes when <see cref="RetryBadCase"/> is on, the first included; when the
    /// last is bad as well, it is kept. Default 3, the publisher's <c>retry_badcase_max_times</c>. At least 1.
    /// </summary>
    public int MaxAttempts { get; set; } = VoxCpm2SpeechModel.DefaultMaxAttempts;

    /// <summary>
    /// How the seven graphs are loaded and run on the managed interpreter - <see cref="OnnxRunnerOptions.Threads"/>
    /// above all - or <see langword="null"/> (the default) for <see cref="OnnxRunnerOptions"/>' defaults. The same
    /// options apply to every graph.
    /// </summary>
    public OnnxRunnerOptions RunnerOptions { get; set; }
}
