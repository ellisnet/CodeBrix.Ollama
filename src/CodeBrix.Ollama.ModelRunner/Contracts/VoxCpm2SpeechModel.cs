using System;
using System.Collections.Generic;
using System.IO;
using System.Threading;
using System.Threading.Tasks;
using CodeBrix.Ollama.Core;

namespace CodeBrix.Ollama.ModelRunner;

/// <summary>
/// The entry point for VoxCPM2, a 2B tokenizer-free text-to-speech model that speaks thirty languages at 48 kHz
/// in a voice described in plain words: loads the bundle of seven ONNX graphs CodeBrix.Ollama.ModelManager
/// exports from the publisher's checkpoint into an <see cref="ISpeechModel"/>, run entirely on the managed
/// interpreter.
/// </summary>
/// <remarks>
/// <para>
/// THE BUNDLE. ModelManager's <c>ExportRoute.VoxCpm2</c> turns the ORIGINAL <c>openbmb/VoxCPM2</c> checkpoint
/// (<c>model.safetensors</c> and <c>audiovae.pth</c>) into seven graphs - the token embedding, the text-semantic
/// language model with its key/value cache and FSQ, the residual acoustic language model with its cache, the
/// local encoder, the local diffusion transformer, the heads and the audio VAE decoder - with their linear
/// layers 8-bit, a <c>voxcpm2.json</c> (format <c>codebrix.voxcpm2.v1</c>) that describes them and every
/// constant, and the publisher's own tokenizer files. Nothing is fetched by this package and nothing needs to be
/// installed; there is no Python anywhere in it.
/// </para>
/// <para>
/// WHAT IT DOES IS THE PUBLISHER'S VOICE DESIGN. The text it is given is
/// <c>(voice description)text to speak</c>, exactly as the publisher's command line builds it - the description
/// stripped and put in ASCII parentheses straight in front of the text, or the text alone with no description -
/// with whitespace collapsed as <c>VoxCPM.generate</c> collapses it. It is tokenized with the publisher's
/// tokenizer and its Chinese multi-character split, with no beginning-of-sequence token, and the audio-start
/// token appended. Then, patch by patch of 0.16 s: the two language models give the hidden states, the
/// diffusion transformer turns seeded noise into four latent frames over ten Euler steps with classifier-free
/// guidance (CFG-Zero*, scale 2.0), and the stop head decides when the audio ends; a run that does not end in
/// time is retried with the next seed, as <c>retry_badcase</c> does. The audio VAE turns the latents into mono
/// float samples at 48,000 a second. Prompt and reference audio (cloning and continuation) are not part of this
/// bundle.
/// </para>
/// <para>
/// THE NUMBERS THE RESULT REPORTS. A token, for this model, is a patch: one language-model step and four latent
/// frames, 0.16 s of audio. <see cref="SpeechStatistics.PromptTokens"/> is the prompt with the audio-start token;
/// <see cref="SpeechStatistics.GeneratedTokens"/> every patch generated, retried attempts included;
/// <see cref="SpeechStatistics.AudioTokens"/> the patches of the audio returned, the one the stop head ended on
/// included; <see cref="SpeechStatistics.DiscardedTokens"/> the retried attempts' patches;
/// <see cref="SpeechStatistics.CodecFrames"/> the latent frames decoded, 40 ms each;
/// <see cref="SpeechStatistics.Retries"/> how many attempts were thrown away. The seed reported is the one the
/// request named or was given; attempt <c>k</c> draws its noise from that seed plus <c>k</c>, so passing it back
/// reproduces the whole synthesis, retries and all.
/// </para>
/// <para>
/// THE NOISE IS NOT PYTORCH'S. The reference draws its noise with <c>torch.randn</c>; this draws the same
/// distribution from this library's own documented generator - xoshiro256** started through SplitMix64, with
/// the Box-Muller transform, 256 numbers per patch in channel-then-frame order - so a seed here does not
/// reproduce the reference's waveform sample for sample, and the reference's bfloat16 arithmetic differs from
/// this float32 in the last digits too. The speech is the same model's.
/// </para>
/// <para>
/// WHAT IT COSTS. About 3.3 GB of weights, loaded once and held for the life of the model, plus a few hundred
/// megabytes of working memory; the largest graph is loaded first because a load briefly needs more than it
/// keeps. Speed is the managed interpreter's: on an Apple M2 Pro, roughly three seconds of computation per
/// patch, about twenty times slower than real time, nine tenths of it in the diffusion transformer.
/// </para>
/// <para>
/// LONG TEXT. One call writes at most <c>int(6 * L + 10)</c> patches for a text of <c>L</c> tokens and at most
/// <see cref="DefaultMaxNewTokens"/>, and the model was trained on single utterances: split long text at
/// sentence boundaries and synthesize the pieces with the same voice description.
/// </para>
/// </remarks>
public static class VoxCpm2SpeechModel
{
    /// <summary>The model's kind, as <see cref="SpeechModelMetadata.Kind"/> reports it.</summary>
    public const string Kind = "voxcpm2";

    /// <summary>The sample frames per second of everything the published model writes: the audio VAE's 48 kHz.</summary>
    public const int SampleRate = 48000;

    /// <summary>The publisher's Euler steps per patch.</summary>
    public const int DefaultInferenceTimesteps = 10;

    /// <summary>The publisher's classifier-free guidance scale.</summary>
    public const float DefaultCfgValue = 2.0f;

    /// <summary>The publisher's attempts for a synthesis that runs away.</summary>
    public const int DefaultMaxAttempts = 3;

    /// <summary>The publisher's <c>max_len</c>: the most patches one call may write, about 655 seconds.</summary>
    public const int DefaultMaxNewTokens = 4096;

    /// <summary>The fewest patches the audio can have: the publisher's <c>min_len = 2</c>, which obeys the stop head from the fourth patch on.</summary>
    public const int DefaultMinNewTokens = 4;

    /// <summary>
    /// The languages the model card lists, as BCP-47 primary language subtags: thirty languages, with Norwegian
    /// also as <c>nb</c> and <c>nn</c>, and Cantonese, Wu and Min Nan beside Chinese. The model takes no language
    /// input - it reads the language from the text - so a request's language is only checked against this list.
    /// </summary>
    public static IReadOnlyList<string> Languages { get; } = Array.AsReadOnly(new[]
    {
        "ar", "da", "de", "el", "en", "es", "fi", "fr", "he", "hi", "id", "it", "ja", "km", "ko", "lo", "ms", "my",
        "nan", "nb", "nl", "nn", "no", "pl", "pt", "ru", "sv", "sw", "th", "tl", "tr", "vi", "wuu", "yue", "zh",
    });

    /// <summary>
    /// Loads VoxCPM2 out of its exported bundle held as (logical file name to path) pairs - the blobs of a
    /// content-addressed store, for instance.
    /// </summary>
    /// <param name="bundleFiles">
    /// The bundle's files, the export's name for each against the path it is really at: <c>voxcpm2.json</c>,
    /// the seven graphs and their <c>.onnx.data</c> side files, <c>tokenizer.json</c> and
    /// <c>tokenizer_config.json</c>.
    /// </param>
    /// <param name="options">How to load and run it, or <see langword="null"/> for the publisher's defaults.</param>
    /// <param name="cancellationToken">A token to cancel the load.</param>
    /// <returns>The model. Dispose it to release the graphs.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="bundleFiles"/> is <see langword="null"/>.</exception>
    /// <exception cref="ArgumentException">An option is out of range.</exception>
    /// <exception cref="ModelLoadException">
    /// A file is missing or unreadable, <c>voxcpm2.json</c> is not a <c>codebrix.voxcpm2.v1</c> description or is
    /// inconsistent, the tokenizer is not one this library reads, or a graph is not the one the metadata describes.
    /// </exception>
    public static Task<ISpeechModel> LoadFromFilesAsync(
        IReadOnlyDictionary<string, string> bundleFiles,
        VoxCpm2Options options = null,
        CancellationToken cancellationToken = default)
    {
        RequireCoreContract();
        if (bundleFiles == null) throw new ArgumentNullException(nameof(bundleFiles));

        return VoxCpm2SpeechDriver.LoadAsync(bundleFiles, Copy(options), cancellationToken);
    }

    /// <summary>Loads VoxCPM2 out of its exported bundle laid out as a directory.</summary>
    /// <param name="bundleDirectory">The directory holding <c>voxcpm2.json</c> and every file it names.</param>
    /// <param name="options">How to load and run it, or <see langword="null"/> for the publisher's defaults.</param>
    /// <param name="cancellationToken">A token to cancel the load.</param>
    /// <returns>The model. Dispose it to release the graphs.</returns>
    /// <exception cref="ArgumentException"><paramref name="bundleDirectory"/> is not set, or an option is out of range.</exception>
    /// <exception cref="ModelLoadException">
    /// The directory or a file is missing or unreadable, or the bundle is not a VoxCPM2 bundle this library reads.
    /// </exception>
    public static Task<ISpeechModel> LoadFromDirectoryAsync(
        string bundleDirectory,
        VoxCpm2Options options = null,
        CancellationToken cancellationToken = default)
    {
        RequireCoreContract();
        if (string.IsNullOrWhiteSpace(bundleDirectory))
        {
            throw new ArgumentException("The VoxCPM2 bundle's directory is required.", nameof(bundleDirectory));
        }

        VoxCpm2Options settings = Copy(options);
        if (!Directory.Exists(bundleDirectory))
        {
            throw new ModelLoadException($"There is no VoxCPM2 bundle directory at '{bundleDirectory}'.");
        }

        Dictionary<string, string> files = new Dictionary<string, string>(StringComparer.Ordinal);
        string root = Path.GetFullPath(bundleDirectory);
        foreach (string path in Directory.EnumerateFiles(root, "*", SearchOption.AllDirectories))
        {
            files[Path.GetRelativePath(root, path).Replace(Path.DirectorySeparatorChar, '/')] = path;
        }

        return VoxCpm2SpeechDriver.LoadAsync(files, settings, cancellationToken);
    }

    /// <summary>A copy of the caller's options, checked, so that changing them later changes nothing here.</summary>
    private static VoxCpm2Options Copy(VoxCpm2Options options)
    {
        VoxCpm2Options source = options ?? new VoxCpm2Options();
        if (source.InferenceTimesteps < 1)
        {
            throw new ArgumentException(
                $"{nameof(VoxCpm2Options)}.{nameof(VoxCpm2Options.InferenceTimesteps)} must be at least 1.", nameof(options));
        }

        if (!float.IsFinite(source.CfgValue) || source.CfgValue < 0f)
        {
            throw new ArgumentException(
                $"{nameof(VoxCpm2Options)}.{nameof(VoxCpm2Options.CfgValue)} must be finite and at least 0.", nameof(options));
        }

        if (source.MaxAttempts < 1)
        {
            throw new ArgumentException(
                $"{nameof(VoxCpm2Options)}.{nameof(VoxCpm2Options.MaxAttempts)} must be at least 1.", nameof(options));
        }

        return new VoxCpm2Options
        {
            InferenceTimesteps = source.InferenceTimesteps,
            CfgValue = source.CfgValue,
            RetryBadCase = source.RetryBadCase,
            MaxAttempts = source.MaxAttempts,
            RunnerOptions = source.RunnerOptions?.Copy(),
        };
    }

    //The door a SPEECH MODEL comes in through reaches CodeBrix.Ollama.Core - the graphs are read by the ONNX
    //codec that lives there - so a mismatched install is told so here, in a sentence of its own.
    private static void RequireCoreContract() =>
        CoreContract.Require(CoreContract.Revision, "CodeBrix.Ollama.ModelRunner");
}
