using System;
using System.Threading;
using System.Threading.Tasks;
using CodeBrix.Ollama.ModelRunner;
using RunnerFinishReason = CodeBrix.Ollama.ModelRunner.FinishReason;
using RunnerSpeechRequest = CodeBrix.Ollama.ModelRunner.SpeechRequest;
using RunnerSpeechResult = CodeBrix.Ollama.ModelRunner.SpeechResult;

namespace SpeechModelTester.ModelRunning;

/// <summary>
/// A loaded <see cref="ISpeechModel"/> as the application sees it: the application's request mapped onto
/// ModelRunner's, ModelRunner's result and statistics mapped back, and every failure translated into a
/// <see cref="SpeechRunningException"/>. It owns the model and disposes it.
/// </summary>
internal sealed class SpeechModelSynthesizer : ISpeechSynthesizer
{
    private readonly ISpeechModel _model;
    private readonly bool _passesLanguage;
    private readonly SpeechLanguageSet _languages;
    private bool _disposed;

    /// <summary>
    /// Wraps a loaded model.
    /// </summary>
    /// <param name="modelName">The model's name, as the catalogue spells it.</param>
    /// <param name="model">The model, which this now owns.</param>
    /// <param name="passesLanguage">Whether the model is handed the request's language.</param>
    /// <param name="languages">
    /// The languages the model takes, which turn the request's language into its code, or
    /// <see langword="null"/> to hand it on as written.
    /// </param>
    public SpeechModelSynthesizer(string modelName, ISpeechModel model, bool passesLanguage, SpeechLanguageSet languages = null)
    {
        ModelName = modelName;
        _model = model;
        _passesLanguage = passesLanguage;
        _languages = languages;
    }

    /// <inheritdoc />
    public string ModelName { get; }

    /// <summary>Gets what the model says about itself.</summary>
    public SpeechModelMetadata Metadata
    {
        get { return _model.Metadata; }
    }

    /// <inheritdoc />
    public async Task<SpeechResult> SynthesizeAsync(SpeechRequest request, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(request);
        ObjectDisposedException.ThrowIf(_disposed, this);

        RunnerSpeechRequest runnerRequest = ToRunnerRequest(request);

        RunnerSpeechResult result;
        try
        {
            result = await _model.SynthesizeAsync(runnerRequest, cancellationToken).ConfigureAwait(false);
        }
        catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
        {
            throw;
        }
        catch (ArgumentException exception)
        {
            // ArgumentOutOfRangeException included: an override out of the model's range, a language it does
            // not take, a text that needs more context than the model was loaded with.
            throw new SpeechRunningException(DescribeRefusal(exception), SpeechRunningFailure.InvalidSetting, exception);
        }
        catch (NotSupportedException exception)
        {
            throw new SpeechRunningException(
                ModelName + " cannot honour a generation override: " + exception.Message,
                SpeechRunningFailure.InvalidSetting,
                exception);
        }
        catch (Exception exception)
        {
            throw new SpeechRunningException(
                "generating speech with " + ModelName + " failed: " + exception.Message,
                SpeechRunningFailure.GenerationFailed,
                exception);
        }

        if (result == null)
        {
            throw new SpeechRunningException(
                "generating speech with " + ModelName + " failed: the model returned nothing.",
                SpeechRunningFailure.GenerationFailed);
        }

        return ToSpeechResult(result, runnerRequest.Language);
    }

    /// <summary>Disposes the model.</summary>
    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        _model.Dispose();
    }

    /// <summary>
    /// The application's request in ModelRunner's terms.
    /// </summary>
    /// <param name="request">The application's request.</param>
    /// <returns>ModelRunner's request.</returns>
    /// <exception cref="SpeechRunningException">An override, or the language, is not valid.</exception>
    internal RunnerSpeechRequest ToRunnerRequest(SpeechRequest request)
    {
        string language = null;
        if (_passesLanguage)
        {
            language = _languages == null ? request.Language : _languages.Resolve(request.Language);
        }

        return new RunnerSpeechRequest(request.Text)
        {
            VoiceDescription = request.Voice,
            Language = language,
            Seed = request.Seed,
            Options = SpeechGenerationOverrides.ToOptions(ModelName, request.Generation)
        };
    }

    /// <summary>
    /// ModelRunner's result in the application's terms.
    /// </summary>
    /// <param name="result">ModelRunner's result.</param>
    /// <param name="language">The language the model was handed, or <see langword="null"/>.</param>
    /// <returns>The application's result.</returns>
    internal static SpeechResult ToSpeechResult(RunnerSpeechResult result, string language = null)
    {
        SpeechStatistics statistics = result.Statistics ?? new SpeechStatistics();
        var stats = new SpeechGenerationStats(
            Math.Max(0, statistics.PromptTokens),
            Math.Max(0, statistics.GeneratedTokens),
            DescribeFinishReason(result.FinishReason))
        {
            AudioTokens = Math.Max(0, statistics.AudioTokens),
            DiscardedTokens = Math.Max(0, statistics.DiscardedTokens),
            Retries = Math.Max(0, statistics.Retries),
            CodecFrames = Math.Max(0, statistics.CodecFrames),
            PromptDuration = NotNegative(statistics.PromptDuration),
            GenerationDuration = NotNegative(statistics.GenerationDuration),
            DecodeDuration = NotNegative(statistics.DecodeDuration),
            TotalDuration = NotNegative(statistics.TotalDuration),
            IsTruncated = result.IsTruncated
        };

        return new SpeechResult(result.Samples, result.SampleRate, result.Channels, stats) { Language = language };
    }

    /// <summary>
    /// Why generation stopped, in words.
    /// </summary>
    /// <param name="reason">ModelRunner's reason.</param>
    /// <returns>A phrase, or <see langword="null"/> when there is none.</returns>
    internal static string DescribeFinishReason(RunnerFinishReason reason)
    {
        switch (reason)
        {
            case RunnerFinishReason.None:
                return null;
            case RunnerFinishReason.Stop:
                return "end of speech";
            case RunnerFinishReason.Length:
                return "token limit reached (" + SpeechGenerationOverrides.MaxNewTokens + ")";
            case RunnerFinishReason.ContextFull:
                return "context full";
            case RunnerFinishReason.StopSequence:
                return "stop sequence";
            default:
                return reason.ToString().ToLowerInvariant();
        }
    }

    /// <summary>
    /// The message for a request the model refused, naming the override in the settings file's words when the
    /// refusal is about one.
    /// </summary>
    /// <param name="exception">The refusal.</param>
    /// <returns>The message.</returns>
    private string DescribeRefusal(ArgumentException exception)
    {
        string setting = SpeechGenerationOverrides.FromOptionName(exception.ParamName);
        return setting == null
            ? ModelName + " refused the request: " + exception.Message
            : ModelName + " refused 'generation." + setting + "': " + exception.Message;
    }

    private static TimeSpan NotNegative(TimeSpan value)
    {
        return value < TimeSpan.Zero ? TimeSpan.Zero : value;
    }
}
