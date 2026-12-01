using System;

namespace CodeBrix.Ollama.ModelRunner; //was previously: Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign generation_config.json@5ecdb67 and QwenLM/Qwen3-TTS modeling_qwen3_tts.py@022e286 generate (L2044-2066);

/// <summary>
/// The talker's generation settings for one Qwen3-TTS synthesis - the checkpoint's, with a request's
/// overrides applied - and the code predictor's, which the model was loaded with.
/// </summary>
/// <remarks>
/// <para>
/// THE TALKER'S DEFAULTS are <c>generation_config.json</c>'s, identical in every 1.7B checkpoint:
/// <c>do_sample=true, temperature=0.9, top_k=50, top_p=1.0, repetition_penalty=1.05</c>; the reference's
/// <c>generate</c> adds <c>min_new_tokens=2</c> and stops on <c>codec_eos_token_id</c> 2150. Its
/// <c>max_new_tokens</c> is 8192; the default here is <see cref="Qwen3TtsSpeechModel.DefaultMaxNewTokens"/>
/// (2048), which fits the default context.
/// </para>
/// <para>
/// THE MAPPING of <see cref="SpeechGenerationOptions"/>: <c>Temperature</c>, <c>TopP</c>, <c>TopK</c> and
/// <c>RepetitionPenalty</c> are the talker's; a token is one talker code, which is one 80 ms frame, so
/// <c>MaxNewTokens</c> is the frame limit (12.5 per second of audio) and <c>MinNewTokens</c> the frames before
/// end-of-speech may be sampled. None of them reaches the code predictor, whose settings are
/// <see cref="Qwen3TtsOptions"/>'.
/// </para>
/// </remarks>
internal sealed class Qwen3TtsSettings
{
    private Qwen3TtsSettings(float temperature, float topP, int topK, float repetitionPenalty, int maxNewTokens, int minNewTokens)
    {
        Temperature = temperature;
        TopP = topP;
        TopK = topK;
        RepetitionPenalty = repetitionPenalty;
        MaxNewTokens = maxNewTokens;
        MinNewTokens = minNewTokens;
    }

    /// <summary>The talker's sampling temperature; 0 takes the most likely code.</summary>
    internal float Temperature { get; }

    /// <summary>The talker's top-p.</summary>
    internal float TopP { get; }

    /// <summary>The talker's top-k; 0 keeps every code.</summary>
    internal int TopK { get; }

    /// <summary>The talker's repetition penalty over every distinct code generated so far.</summary>
    internal float RepetitionPenalty { get; }

    /// <summary>The most frames to generate.</summary>
    internal int MaxNewTokens { get; }

    /// <summary>The frames to generate before end-of-speech may be sampled.</summary>
    internal int MinNewTokens { get; }

    /// <summary>The checkpoint's settings with a request's overrides applied, each checked against its range.</summary>
    /// <param name="overrides">The request's overrides, or <see langword="null"/> for none.</param>
    /// <returns>The settings.</returns>
    /// <exception cref="ArgumentOutOfRangeException">An override is outside its range.</exception>
    internal static Qwen3TtsSettings Resolve(SpeechGenerationOptions overrides)
    {
        SpeechGenerationOptions given = overrides ?? new SpeechGenerationOptions();

        float temperature = given.Temperature ?? Qwen3TtsSpeechModel.DefaultTemperature;
        if (!float.IsFinite(temperature) || temperature < 0f)
        {
            throw new ArgumentOutOfRangeException(nameof(SpeechGenerationOptions.Temperature), temperature,
                "The temperature must be finite and at least 0.");
        }

        float topP = given.TopP ?? Qwen3TtsSpeechModel.DefaultTopP;
        if (!float.IsFinite(topP) || topP <= 0f || topP > 1f)
        {
            throw new ArgumentOutOfRangeException(nameof(SpeechGenerationOptions.TopP), topP,
                "Top-p must be above 0 and at most 1.");
        }

        int topK = given.TopK ?? Qwen3TtsSpeechModel.DefaultTopK;
        if (topK < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(SpeechGenerationOptions.TopK), topK,
                "Top-k must be at least 0; 0 keeps every code.");
        }

        float penalty = given.RepetitionPenalty ?? Qwen3TtsSpeechModel.DefaultRepetitionPenalty;
        if (!float.IsFinite(penalty) || penalty <= 0f)
        {
            throw new ArgumentOutOfRangeException(nameof(SpeechGenerationOptions.RepetitionPenalty), penalty,
                "The repetition penalty must be finite and above 0; 1 applies none.");
        }

        int maximum = given.MaxNewTokens ?? Qwen3TtsSpeechModel.DefaultMaxNewTokens;
        if (maximum < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(SpeechGenerationOptions.MaxNewTokens), maximum,
                "At least one frame must be allowed.");
        }

        // The reference's minimum gives way to a smaller maximum the caller asked for; a minimum the caller
        // asked for does not.
        int minimum = given.MinNewTokens ?? Math.Min(Qwen3TtsSpeechModel.DefaultMinNewTokens, maximum);
        if (minimum < 0 || minimum > maximum)
        {
            throw new ArgumentOutOfRangeException(nameof(SpeechGenerationOptions.MinNewTokens), minimum,
                $"The minimum must be at least 0 and at most the maximum ({maximum}).");
        }

        return new Qwen3TtsSettings(temperature, topP, topK, penalty, maximum, minimum);
    }
}
