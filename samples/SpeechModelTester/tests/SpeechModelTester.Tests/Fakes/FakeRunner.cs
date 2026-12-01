using System;
using System.Threading;
using System.Threading.Tasks;
using SpeechModelTester.ModelRunning;

namespace SpeechModelTester.Tests;

/// <summary>
/// A runner that loads nothing and "speaks" a fixed length of silence, fails on request, and records what
/// it was handed. One instance stands for every model.
/// </summary>
internal sealed class FakeRunner
{
    private readonly ManualTimeProvider _time;

    /// <summary>
    /// Creates the runner.
    /// </summary>
    /// <param name="time">The clock loading and generating move.</param>
    public FakeRunner(ManualTimeProvider time)
    {
        _time = time;
    }

    /// <summary>Gets or sets what loading throws, or <see langword="null"/> to succeed.</summary>
    public Exception LoadFailure { get; set; }

    /// <summary>Gets or sets what generating throws, or <see langword="null"/> to succeed.</summary>
    public Exception GenerateFailure { get; set; }

    /// <summary>Gets or sets the sample rate of the audio.</summary>
    public int SampleRate { get; set; } = 24_000;

    /// <summary>Gets or sets how long the audio plays for.</summary>
    public TimeSpan AudioDuration { get; set; } = TimeSpan.FromSeconds(2);

    /// <summary>Gets or sets how long loading takes on the manual clock.</summary>
    public TimeSpan LoadTime { get; set; } = TimeSpan.FromSeconds(2);

    /// <summary>Gets or sets how long generating takes on the manual clock.</summary>
    public TimeSpan GenerateTime { get; set; } = TimeSpan.FromSeconds(3);

    /// <summary>
    /// Gets or sets what the "model" reports about a generation: by default 12 prompt tokens, 345 generated,
    /// 49 codec frames and the model's own timings, ended by the model.
    /// </summary>
    public SpeechGenerationStats Stats { get; set; } = new SpeechGenerationStats(12, 345, "end of speech")
    {
        AudioTokens = 343,
        DiscardedTokens = 2,
        CodecFrames = 49,
        PromptDuration = TimeSpan.FromSeconds(0.1),
        GenerationDuration = TimeSpan.FromSeconds(2.3),
        DecodeDuration = TimeSpan.FromSeconds(0.5),
        TotalDuration = TimeSpan.FromSeconds(2.9)
    };

    /// <summary>
    /// Gets or sets the language the "model" says it was handed, or <see langword="null"/> for the request's
    /// language as written.
    /// </summary>
    public string LanguageUsed { get; set; }

    /// <summary>Gets or sets what checking a request before the run throws, or <see langword="null"/> to accept it.</summary>
    public Exception CheckFailure { get; set; }

    /// <summary>Gets how many requests were checked before the run.</summary>
    public int Checks { get; private set; }

    /// <summary>Gets the files the last load was handed, or <see langword="null"/>.</summary>
    public SpeechModelFiles LoadedFiles { get; private set; }

    /// <summary>Gets the last request, or <see langword="null"/>.</summary>
    public SpeechRequest LastRequest { get; private set; }

    /// <summary>Gets whether the last synthesizer was disposed.</summary>
    public bool SynthesizerDisposed { get; private set; }

    /// <summary>
    /// A registry with this runner's loader for every model the application knows.
    /// </summary>
    /// <returns>The registry.</returns>
    public SpeechSynthesizerRegistry CreateRegistry()
    {
        return new SpeechSynthesizerRegistry(new ISpeechSynthesizerLoader[]
        {
            new Loader(this, KnownSpeechModels.Maya1),
            new Loader(this, KnownSpeechModels.Qwen3TtsVoiceDesign),
            new Loader(this, KnownSpeechModels.VoxCpm2)
        });
    }

    /// <summary>The loader for one model.</summary>
    private sealed class Loader : ISpeechSynthesizerLoader
    {
        private readonly FakeRunner _runner;

        public Loader(FakeRunner runner, string modelName)
        {
            _runner = runner;
            ModelName = modelName;
        }

        public string ModelName { get; }

        public void CheckRequest(SpeechRequest request)
        {
            _runner.Checks++;
            if (_runner.CheckFailure != null)
            {
                throw _runner.CheckFailure;
            }
        }

        public Task<ISpeechSynthesizer> LoadAsync(SpeechModelFiles files, CancellationToken cancellationToken = default)
        {
            cancellationToken.ThrowIfCancellationRequested();
            _runner.LoadedFiles = files;
            _runner._time.Advance(_runner.LoadTime);
            if (_runner.LoadFailure != null)
            {
                return Task.FromException<ISpeechSynthesizer>(_runner.LoadFailure);
            }
            return Task.FromResult<ISpeechSynthesizer>(new Synthesizer(_runner, ModelName));
        }
    }

    /// <summary>The "loaded" model.</summary>
    private sealed class Synthesizer : ISpeechSynthesizer
    {
        private readonly FakeRunner _runner;

        public Synthesizer(FakeRunner runner, string modelName)
        {
            _runner = runner;
            ModelName = modelName;
        }

        public string ModelName { get; }

        public Task<SpeechResult> SynthesizeAsync(SpeechRequest request, CancellationToken cancellationToken = default)
        {
            cancellationToken.ThrowIfCancellationRequested();
            _runner.LastRequest = request;
            _runner._time.Advance(_runner.GenerateTime);
            if (_runner.GenerateFailure != null)
            {
                return Task.FromException<SpeechResult>(_runner.GenerateFailure);
            }

            var samples = new float[(int)(_runner.AudioDuration.TotalSeconds * _runner.SampleRate)];
            return Task.FromResult(new SpeechResult(
                samples, _runner.SampleRate, 1, _runner.Stats) { Language = _runner.LanguageUsed ?? request.Language });
        }

        public void Dispose()
        {
            _runner.SynthesizerDisposed = true;
        }
    }
}
