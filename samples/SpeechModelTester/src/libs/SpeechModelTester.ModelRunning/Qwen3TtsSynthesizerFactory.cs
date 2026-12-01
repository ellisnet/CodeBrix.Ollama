using System;
using System.Collections.Generic;
using System.Globalization;
using System.Threading;
using System.Threading.Tasks;
using CodeBrix.Ollama.ModelRunner;

namespace SpeechModelTester.ModelRunning;

/// <summary>
/// Qwen3-TTS VoiceDesign's part of loading and checking: which of its files go where, which languages it takes,
/// and what it refuses before anything is downloaded. Everything else - the request, the result, the failures -
/// is <see cref="SpeechModelLoader"/>'s, which is the same for every model.
/// </summary>
/// <remarks>
/// <para>
/// FILES. Qwen3-TTS is ONE stored model of TWO files, both made by the one-time setup from
/// Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign (the <see cref="KnownSpeechModels.SpeechModelGgufRole"/> part): the
/// talker, its weights file, and the projector (code predictor and code2wav decoder), its first projector file.
/// They are loaded with <see cref="Qwen3TtsSpeechModel.LoadFromFilesAsync"/> and the defaults of
/// <see cref="Qwen3TtsOptions"/>: a 4096-position context, the engine's own threads and accelerator, and the
/// code predictor's sampling as the checkpoint ships it (temperature 0.9, top-k 50, top-p 1.0) - those are fixed
/// for the model's life and are not generation overrides. A model that takes no voice description (a Base
/// checkpoint under this name) is refused, because the settings file's "voice" would be ignored.
/// </para>
/// <para>
/// REQUEST. "voice" is the voice description; "language" is one of <see cref="Languages"/> or "auto"; the seed
/// decides both of the model's random streams. The six generation overrides all apply, to the talker: a token is
/// one talker code, which is one 80 ms frame (12.5 per second of audio), so max_new_tokens is the frame limit
/// (default 2048, 163.8 s) and min_new_tokens the frames before the speech may end (default 2). The talker's
/// defaults are the checkpoint's: temperature 0.9, top_p 1.0, top_k 50, repetition_penalty 1.05.
/// </para>
/// </remarks>
public static class Qwen3TtsSynthesizerFactory
{
    /// <summary>
    /// The talker's context, in positions, which the prompt and every frame share: <see cref="Qwen3TtsOptions"/>'
    /// default, which this factory loads with.
    /// </summary>
    public static readonly int ContextSize = checked((int)new Qwen3TtsOptions().ContextSize);

    /// <summary>
    /// The languages Qwen3-TTS 1.7B takes - the ten its vocabulary carries, in the order of their codec tokens,
    /// as ModelRunner lists them in <see cref="SpeechModelMetadata.Languages"/> - with the English names Qwen's own
    /// examples use.
    /// </summary>
    public static SpeechLanguageSet Languages { get; } = new SpeechLanguageSet(
        KnownSpeechModels.Qwen3TtsVoiceDesign,
        new[]
        {
            new KeyValuePair<string, string>("en", "English"),
            new KeyValuePair<string, string>("de", "German"),
            new KeyValuePair<string, string>("es", "Spanish"),
            new KeyValuePair<string, string>("zh", "Chinese"),
            new KeyValuePair<string, string>("ja", "Japanese"),
            new KeyValuePair<string, string>("fr", "French"),
            new KeyValuePair<string, string>("ko", "Korean"),
            new KeyValuePair<string, string>("ru", "Russian"),
            new KeyValuePair<string, string>("it", "Italian"),
            new KeyValuePair<string, string>("pt", "Portuguese")
        });

    /// <summary>
    /// Qwen3-TTS VoiceDesign's loader: <see cref="SpeechModelLoader"/> over <see cref="LoadAsync"/>, with
    /// <see cref="Languages"/> and <see cref="CheckRequest"/>.
    /// </summary>
    /// <returns>The loader.</returns>
    public static SpeechModelLoader CreateLoader()
    {
        return new SpeechModelLoader(KnownSpeechModels.Qwen3TtsVoiceDesign, LoadAsync, Languages, CheckRequest);
    }

    /// <summary>
    /// Loads Qwen3-TTS from its prepared files.
    /// </summary>
    /// <param name="files">The prepared files: the converted GGUF model, with its projector.</param>
    /// <param name="cancellationToken">A token that cancels the load.</param>
    /// <returns>The loaded model.</returns>
    /// <exception cref="SpeechRunningException">
    /// <see cref="SpeechRunningFailure.MissingFiles"/>: the GGUF part, its weights file or its projector is not
    /// among the files. <see cref="SpeechRunningFailure.LoadFailed"/>: the model loaded takes no voice
    /// description.
    /// </exception>
    /// <exception cref="ModelLoadException">Either file is unreadable, or is not what Qwen3-TTS needs.</exception>
    public static async Task<ISpeechModel> LoadAsync(SpeechModelFiles files, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(files);

        SpeechModelComponent speech = files.RequireComponent(KnownSpeechModels.SpeechModelGgufRole);
        if (string.IsNullOrWhiteSpace(speech.ModelPath))
        {
            throw new SpeechRunningException(
                speech.Name + " is not a GGUF model: the store gave no weights file for it.",
                SpeechRunningFailure.MissingFiles);
        }
        if (speech.ProjectorPaths.Count == 0)
        {
            throw new SpeechRunningException(
                speech.Name + " has no projector. Qwen3-TTS is two files - the talker and a projector holding the code "
                    + "predictor and the code2wav decoder - and the store holds only the talker under this name, so it "
                    + "was not written by ModelManager's Qwen3-TTS conversion. Delete " + speech.Name
                    + " from the model store and run again: the one-time setup then converts the checkpoint again.",
                SpeechRunningFailure.MissingFiles);
        }

        ISpeechModel model = await Qwen3TtsSpeechModel
            .LoadFromFilesAsync(speech.ModelPath, speech.ProjectorPaths[0], new Qwen3TtsOptions(), cancellationToken)
            .ConfigureAwait(false);

        return await RequireVoiceDesignAsync(model, speech.Name).ConfigureAwait(false);
    }

    /// <summary>
    /// Keeps a loaded model only when it takes a voice description, as VoiceDesign does; a Base checkpoint under
    /// this name would ignore the settings file's "voice" and choose a voice of its own.
    /// </summary>
    /// <param name="model">The loaded model; disposed when it is refused.</param>
    /// <param name="name">What the store calls it, for the message.</param>
    /// <returns>The model.</returns>
    /// <exception cref="SpeechRunningException"><see cref="SpeechRunningFailure.LoadFailed"/>: it takes no description.</exception>
    internal static async Task<ISpeechModel> RequireVoiceDesignAsync(ISpeechModel model, string name)
    {
        if (model.Metadata == null || model.Metadata.AcceptsVoiceDescription)
        {
            return model;
        }

        await model.DisposeAsync().ConfigureAwait(false);
        throw new SpeechRunningException(
            name + " loaded as a Qwen3-TTS model that takes no voice description (a Base checkpoint, not VoiceDesign), "
                + "so the settings file's \"voice\" would be ignored.",
            SpeechRunningFailure.LoadFailed);
    }

    /// <summary>
    /// What Qwen3-TTS refuses that the generation overrides' own ranges allow: frames that cannot fit the context
    /// beside a prompt, and a minimum above the default maximum. Checked before anything is downloaded.
    /// </summary>
    /// <param name="request">The request.</param>
    /// <param name="options">Its overrides as ModelRunner's options, or <see langword="null"/> for none.</param>
    /// <returns>The problems, each in the settings file's words and without a full stop; empty when there are none.</returns>
    internal static IEnumerable<string> CheckRequest(SpeechRequest request, SpeechGenerationOptions options)
    {
        var problems = new List<string>();
        if (options == null)
        {
            return problems;
        }

        if (options.MaxNewTokens.HasValue && options.MaxNewTokens.Value >= ContextSize)
        {
            problems.Add("'generation." + SpeechGenerationOverrides.MaxNewTokens + "' must be below "
                + ContextSize.ToString("N0", CultureInfo.InvariantCulture) + " for " + KnownSpeechModels.Qwen3TtsVoiceDesign
                + ", whose " + ContextSize.ToString("N0", CultureInfo.InvariantCulture)
                + "-position context holds the prompt as well as every 80 ms frame (the default, "
                + Qwen3TtsSpeechModel.DefaultMaxNewTokens.ToString("N0", CultureInfo.InvariantCulture)
                + ", is 163.8 s of audio); " + options.MaxNewTokens.Value.ToString(CultureInfo.InvariantCulture)
                + " is not");
        }

        if (options.MinNewTokens.HasValue && !options.MaxNewTokens.HasValue
            && options.MinNewTokens.Value > Qwen3TtsSpeechModel.DefaultMaxNewTokens)
        {
            problems.Add("'generation." + SpeechGenerationOverrides.MinNewTokens + "' ("
                + options.MinNewTokens.Value.ToString(CultureInfo.InvariantCulture) + ") must not be more than "
                + KnownSpeechModels.Qwen3TtsVoiceDesign + "'s default max_new_tokens ("
                + Qwen3TtsSpeechModel.DefaultMaxNewTokens.ToString(CultureInfo.InvariantCulture)
                + "); raise 'generation." + SpeechGenerationOverrides.MaxNewTokens + "' as well");
        }

        return problems;
    }
}
