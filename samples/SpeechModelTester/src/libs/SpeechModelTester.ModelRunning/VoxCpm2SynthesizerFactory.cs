using System;
using System.Collections.Generic;
using System.Globalization;
using System.Threading;
using System.Threading.Tasks;
using CodeBrix.Ollama.ModelRunner;

namespace SpeechModelTester.ModelRunning;

/// <summary>
/// VoxCPM2's part of loading and checking: which of its files go where, and which generation overrides it has a
/// use for. Everything else - the request, the result, the failures - is <see cref="SpeechModelLoader"/>'s, which
/// is the same for every model.
/// </summary>
/// <remarks>
/// <para>
/// FILES. VoxCPM2 is the bundle the one-time setup exported from openbmb/VoxCPM2 at int8 (the
/// <see cref="KnownSpeechModels.SpeechModelOnnxRole"/> part): seven graphs with their <c>.onnx.data</c> side files,
/// <c>voxcpm2.json</c> and the tokenizer files. EVERY file of the bundle is handed to
/// <see cref="VoxCpm2SpeechModel.LoadFromFilesAsync"/> as (export's name, blob path) pairs, with the publisher's
/// defaults in <see cref="VoxCpm2Options"/>: ten Euler steps per patch, classifier-free guidance 2.0, and a run
/// the stop head never ended retried with the next seed, three attempts at most. It runs on the managed
/// interpreter, holds about 3.3 GB, and is about twenty times slower than real time.
/// </para>
/// <para>
/// REQUEST. "voice" is the voice description (the model reads "(description)text"); the seed decides the noise,
/// so it reproduces the samples, retries and all. VoxCPM2 takes no language - it reads the language from the
/// text - so the settings file's "language" is not handed on (the catalogue says the model does not use one,
/// and a note says so). Of the overrides it takes only max_new_tokens and min_new_tokens, counted in patches of
/// 0.16 s (defaults 4096 and 4); it samples no tokens, so temperature, top_p, top_k and repetition_penalty mean
/// nothing to it and are refused before anything is downloaded.
/// </para>
/// </remarks>
public static class VoxCpm2SynthesizerFactory
{
    /// <summary>The file of the bundle that describes the graphs; the loader finds every other file through it.</summary>
    public const string DescriptorFile = "voxcpm2.json";

    /// <summary>The generation overrides VoxCPM2 takes: the patch limits.</summary>
    private static readonly string[] TakenOverrides =
    {
        SpeechGenerationOverrides.MaxNewTokens, SpeechGenerationOverrides.MinNewTokens
    };

    /// <summary>
    /// VoxCPM2's loader: <see cref="SpeechModelLoader"/> over <see cref="LoadAsync"/>, with
    /// <see cref="CheckRequest"/>; it takes no language.
    /// </summary>
    /// <returns>The loader.</returns>
    public static SpeechModelLoader CreateLoader()
    {
        return new SpeechModelLoader(KnownSpeechModels.VoxCpm2, LoadAsync, CheckRequest);
    }

    /// <summary>
    /// Loads VoxCPM2 from its prepared files.
    /// </summary>
    /// <param name="files">The prepared files: the ONNX bundle the setup exported.</param>
    /// <param name="cancellationToken">A token that cancels the load.</param>
    /// <returns>The loaded model.</returns>
    /// <exception cref="SpeechRunningException">
    /// <see cref="SpeechRunningFailure.MissingFiles"/>: the ONNX part, or its <c>voxcpm2.json</c>, is not among the
    /// files.
    /// </exception>
    /// <exception cref="ModelLoadException">A file is unreadable, or the bundle is not one ModelRunner reads.</exception>
    public static Task<ISpeechModel> LoadAsync(SpeechModelFiles files, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(files);

        SpeechModelComponent bundle = files.RequireComponent(KnownSpeechModels.SpeechModelOnnxRole);
        bundle.RequireFile(DescriptorFile);

        return VoxCpm2SpeechModel.LoadFromFilesAsync(bundle.Files, new VoxCpm2Options(), cancellationToken);
    }

    /// <summary>
    /// What VoxCPM2 refuses that the generation overrides' own ranges allow: the four sampling overrides, which it
    /// has no use for, and a minimum above its default maximum. Checked before anything is downloaded.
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

        var refused = new List<string>();
        if (options.Temperature.HasValue)
        {
            refused.Add(SpeechGenerationOverrides.Temperature);
        }
        if (options.TopP.HasValue)
        {
            refused.Add(SpeechGenerationOverrides.TopP);
        }
        if (options.TopK.HasValue)
        {
            refused.Add(SpeechGenerationOverrides.TopK);
        }
        if (options.RepetitionPenalty.HasValue)
        {
            refused.Add(SpeechGenerationOverrides.RepetitionPenalty);
        }
        if (refused.Count > 0)
        {
            problems.Add(KnownSpeechModels.VoxCpm2 + " does not take the generation override"
                + (refused.Count == 1 ? " '" : "s '") + string.Join("', '", refused) + "': it samples no tokens - each "
                + "0.16 s patch is drawn from seeded noise by a flow-matching sampler - so only "
                + string.Join(" and ", TakenOverrides) + " (counted in patches) apply to it");
        }

        if (options.MinNewTokens.HasValue && !options.MaxNewTokens.HasValue
            && options.MinNewTokens.Value > VoxCpm2SpeechModel.DefaultMaxNewTokens)
        {
            problems.Add("'generation." + SpeechGenerationOverrides.MinNewTokens + "' ("
                + options.MinNewTokens.Value.ToString(CultureInfo.InvariantCulture) + ") must not be more than "
                + KnownSpeechModels.VoxCpm2 + "'s default max_new_tokens ("
                + VoxCpm2SpeechModel.DefaultMaxNewTokens.ToString(CultureInfo.InvariantCulture)
                + "); raise 'generation." + SpeechGenerationOverrides.MaxNewTokens + "' as well");
        }

        return problems;
    }
}
