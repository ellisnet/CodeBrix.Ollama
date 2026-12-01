using System;
using System.Threading;
using System.Threading.Tasks;
using CodeBrix.Ollama.ModelRunner;
using RunnerSpeechRequest = CodeBrix.Ollama.ModelRunner.SpeechRequest;
using RunnerSpeechResult = CodeBrix.Ollama.ModelRunner.SpeechResult;

namespace SpeechModelTester.ModelRunning.Tests;

/// <summary>
/// A ModelRunner <see cref="ISpeechModel"/> that loads nothing: it records the request it is handed and
/// answers a fixed result, or throws what the test says. ModelRunner documents that tests may implement the
/// interface to stand in for a real model.
/// </summary>
internal sealed class FakeSpeechModel : ISpeechModel
{
    /// <summary>Gets or sets what the model says about itself.</summary>
    public SpeechModelMetadata Metadata { get; set; } = new SpeechModelMetadata(
        "fake", 24_000, 1, true, new[] { "en" }, new[] { "<laugh>" });

    /// <summary>Gets or sets what a synthesis throws, or <see langword="null"/> to answer <see cref="Result"/>.</summary>
    public Exception Failure { get; set; }

    /// <summary>Gets or sets what a synthesis answers.</summary>
    public RunnerSpeechResult Result { get; set; } = new RunnerSpeechResult(
        new[] { 0.5f, -0.25f, 0f, 1f }, 24_000, 1, 1234u, FinishReason.Stop, new SpeechStatistics
        {
            PromptTokens = 12,
            GeneratedTokens = 345,
            AudioTokens = 343,
            DiscardedTokens = 2,
            CodecFrames = 49,
            PromptDuration = TimeSpan.FromSeconds(0.1),
            GenerationDuration = TimeSpan.FromSeconds(3),
            DecodeDuration = TimeSpan.FromSeconds(1.2),
            TotalDuration = TimeSpan.FromSeconds(4.5)
        });

    /// <summary>Gets the last request, or <see langword="null"/>.</summary>
    public RunnerSpeechRequest LastRequest { get; private set; }

    /// <summary>Gets how many times the model was disposed.</summary>
    public int Disposals { get; private set; }

    /// <inheritdoc />
    public Task<RunnerSpeechResult> SynthesizeAsync(RunnerSpeechRequest request, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        LastRequest = request;
        return Failure != null ? Task.FromException<RunnerSpeechResult>(Failure) : Task.FromResult(Result);
    }

    /// <inheritdoc />
    public void Dispose()
    {
        Disposals++;
    }

    /// <inheritdoc />
    public ValueTask DisposeAsync()
    {
        Disposals++;
        return ValueTask.CompletedTask;
    }
}
