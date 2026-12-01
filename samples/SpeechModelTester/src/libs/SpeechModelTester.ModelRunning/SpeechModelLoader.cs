using System;
using System.Collections.Generic;
using System.Threading;
using System.Threading.Tasks;
using CodeBrix.Ollama.ModelRunner;

namespace SpeechModelTester.ModelRunning;

/// <summary>
/// Loads a speech model that CodeBrix.Ollama.ModelRunner runs through its <see cref="ISpeechModel"/> contract,
/// and hands it to the application as an <see cref="ISpeechSynthesizer"/>. The loader is the same for every
/// such model; what differs is only the FACTORY that turns the model's files into a loaded ISpeechModel -
/// for Maya1, <see cref="Maya1SynthesizerFactory.LoadAsync"/>.
/// </summary>
/// <remarks>
/// <para>
/// THE REQUEST is mapped onto ModelRunner's: the text as written; the voice as the voice description; the
/// seed; the language only for a model that takes one (<c>passesLanguage</c>, or a <see cref="SpeechLanguageSet"/>,
/// which also turns "English" or "en-US" into "en"), because the settings file's "language" is documented as
/// used by qwen3-tts-voicedesign alone and ignored, with a note, by the others; and the "generation" overrides
/// (see <see cref="SpeechGenerationOverrides"/>) as SpeechGenerationOptions.
/// </para>
/// <para>
/// <see cref="CheckRequest"/>, before anything is downloaded, checks the overrides, the language against the
/// model's <see cref="SpeechLanguageSet"/>, and whatever the model's own check adds (Qwen3-TTS: frames that
/// cannot fit its context; VoxCPM2: the sampling overrides, which it has no use for) - every problem in one
/// message.
/// </para>
/// <para>
/// FAILURES are translated: a factory that finds a part missing raises
/// <see cref="SpeechRunningFailure.MissingFiles"/> itself; anything else a load throws is
/// <see cref="SpeechRunningFailure.LoadFailed"/>. When generating, a refusal of the request - an argument
/// out of range, a setting the model cannot honour, a language it does not take, a text too long for its
/// context - is <see cref="SpeechRunningFailure.InvalidSetting"/>, which ends the run with exit code 2;
/// anything else is <see cref="SpeechRunningFailure.GenerationFailed"/>. Cancellation travels as it is.
/// </para>
/// </remarks>
public sealed class SpeechModelLoader : ISpeechSynthesizerLoader
{
    private static readonly IEnumerable<string> NoProblems = Array.Empty<string>();

    private readonly Func<SpeechModelFiles, CancellationToken, Task<ISpeechModel>> _factory;
    private readonly Func<SpeechRequest, SpeechGenerationOptions, IEnumerable<string>> _checkRequest;

    /// <summary>
    /// Creates a loader.
    /// </summary>
    /// <param name="modelName">The model it loads, as the catalogue spells it.</param>
    /// <param name="factory">Loads the model from its files; the loader owns, and disposes, what it returns.</param>
    /// <param name="passesLanguage">
    /// Whether the model takes the settings file's "language", which it is then handed exactly as written.
    /// </param>
    /// <exception cref="ArgumentException">The model name is blank.</exception>
    /// <exception cref="ArgumentNullException">The factory is <see langword="null"/>.</exception>
    public SpeechModelLoader(
        string modelName,
        Func<SpeechModelFiles, CancellationToken, Task<ISpeechModel>> factory,
        bool passesLanguage = false)
        : this(modelName, factory, passesLanguage, null, null)
    {
    }

    /// <summary>
    /// Creates a loader for a model that takes no language, with a check of its own.
    /// </summary>
    /// <param name="modelName">The model it loads, as the catalogue spells it.</param>
    /// <param name="factory">Loads the model from its files; the loader owns, and disposes, what it returns.</param>
    /// <param name="checkRequest">
    /// What else the model refuses before anything is downloaded, given the request and its overrides as
    /// ModelRunner's options (or <see langword="null"/> for none): each problem in the settings file's words,
    /// without a full stop. It is asked only when the overrides themselves are valid.
    /// </param>
    /// <exception cref="ArgumentException">The model name is blank.</exception>
    /// <exception cref="ArgumentNullException">The factory or the check is <see langword="null"/>.</exception>
    public SpeechModelLoader(
        string modelName,
        Func<SpeechModelFiles, CancellationToken, Task<ISpeechModel>> factory,
        Func<SpeechRequest, SpeechGenerationOptions, IEnumerable<string>> checkRequest)
        : this(modelName, factory, false, null, checkRequest ?? throw new ArgumentNullException(nameof(checkRequest)))
    {
    }

    /// <summary>
    /// Creates a loader for a model that takes a language from a known set, with a check of its own.
    /// </summary>
    /// <param name="modelName">The model it loads, as the catalogue spells it.</param>
    /// <param name="factory">Loads the model from its files; the loader owns, and disposes, what it returns.</param>
    /// <param name="languages">
    /// The languages the model takes: a language not among them is refused before anything is downloaded, and
    /// one that is is handed on as its code (or "auto").
    /// </param>
    /// <param name="checkRequest">
    /// What else the model refuses before anything is downloaded, given the request and its overrides as
    /// ModelRunner's options (or <see langword="null"/> for none): each problem in the settings file's words,
    /// without a full stop. It is asked only when the overrides themselves are valid. <see langword="null"/>
    /// adds nothing.
    /// </param>
    /// <exception cref="ArgumentException">The model name is blank.</exception>
    /// <exception cref="ArgumentNullException">The factory or the languages is <see langword="null"/>.</exception>
    public SpeechModelLoader(
        string modelName,
        Func<SpeechModelFiles, CancellationToken, Task<ISpeechModel>> factory,
        SpeechLanguageSet languages,
        Func<SpeechRequest, SpeechGenerationOptions, IEnumerable<string>> checkRequest = null)
        : this(modelName, factory, true, languages ?? throw new ArgumentNullException(nameof(languages)), checkRequest)
    {
    }

    private SpeechModelLoader(
        string modelName,
        Func<SpeechModelFiles, CancellationToken, Task<ISpeechModel>> factory,
        bool passesLanguage,
        SpeechLanguageSet languages,
        Func<SpeechRequest, SpeechGenerationOptions, IEnumerable<string>> checkRequest)
    {
        if (string.IsNullOrWhiteSpace(modelName))
        {
            throw new ArgumentException("A model name is required.", nameof(modelName));
        }
        ArgumentNullException.ThrowIfNull(factory);

        ModelName = modelName;
        _factory = factory;
        PassesLanguage = passesLanguage;
        Languages = languages;
        _checkRequest = checkRequest;
    }

    /// <inheritdoc />
    public string ModelName { get; }

    /// <summary>Gets whether the model is handed the settings file's "language".</summary>
    public bool PassesLanguage { get; }

    /// <summary>
    /// Gets the languages the model takes, or <see langword="null"/> when it takes none or any language is
    /// handed on as written.
    /// </summary>
    public SpeechLanguageSet Languages { get; }

    /// <inheritdoc />
    public void CheckRequest(SpeechRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);

        var overrideProblems = new List<string>();
        SpeechGenerationOptions options = SpeechGenerationOverrides.Collect(ModelName, request.Generation, overrideProblems);

        var otherProblems = new List<string>();
        if (Languages != null && !Languages.TryResolve(request.Language, out string _))
        {
            otherProblems.Add(Languages.DescribeRefusal(request.Language));
        }
        if (_checkRequest != null && overrideProblems.Count == 0)
        {
            foreach (string problem in _checkRequest(request, options) ?? NoProblems)
            {
                if (!string.IsNullOrWhiteSpace(problem))
                {
                    otherProblems.Add(problem);
                }
            }
        }

        if (overrideProblems.Count + otherProblems.Count == 0)
        {
            return;
        }

        string message;
        if (otherProblems.Count == 0)
        {
            message = SpeechGenerationOverrides.DescribeProblems(ModelName, overrideProblems);
        }
        else
        {
            var problems = new List<string>(overrideProblems);
            problems.AddRange(otherProblems);
            message = problems.Count == 1
                ? problems[0] + "."
                : "the settings are not valid for " + ModelName + ": " + string.Join("; ", problems) + ".";
        }

        throw new SpeechRunningException(message, SpeechRunningFailure.InvalidSetting);
    }

    /// <inheritdoc />
    public async Task<ISpeechSynthesizer> LoadAsync(SpeechModelFiles files, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(files);
        cancellationToken.ThrowIfCancellationRequested();

        ISpeechModel model;
        try
        {
            model = await _factory(files, cancellationToken).ConfigureAwait(false);
        }
        catch (SpeechRunningException)
        {
            throw;
        }
        catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
        {
            throw;
        }
        catch (Exception exception)
        {
            throw new SpeechRunningException(
                ModelName + " could not be loaded: " + exception.Message,
                SpeechRunningFailure.LoadFailed,
                exception);
        }

        if (model == null)
        {
            throw new SpeechRunningException(
                ModelName + " could not be loaded: its factory returned nothing.", SpeechRunningFailure.LoadFailed);
        }

        return new SpeechModelSynthesizer(ModelName, model, PassesLanguage, Languages);
    }
}
