using System;
using System.Threading;
using System.Threading.Tasks;

namespace CodeBrix.Ollama.ModelRunner;

/// <summary>
/// A loaded text-to-speech model, ready to turn text into audio: the one contract every speech model in this
/// package is reached through, whichever road it runs on and whatever it is made of.
/// </summary>
/// <remarks>
/// <para>
/// ONE CALL, ONE PIECE OF AUDIO. <see cref="SynthesizeAsync"/> takes the text, an optional description of the
/// voice, an optional language and an optional seed, and hands back float samples at the model's own sample
/// rate - <see cref="SpeechModelMetadata.SampleRate"/> - with everything needed to save them as a WAV file.
/// What sits underneath differs from model to model: a GGUF language model writing audio codes and a neural
/// codec turning them into a waveform, or a managed ONNX pipeline; none of that is visible here.
/// </para>
/// <para>
/// THE SEED DECIDES THE AUDIO. Leave <see cref="SpeechRequest.Seed"/> unset and a fresh one is drawn; either
/// way <see cref="SpeechResult.Seed"/> reports the seed that was used, and passing it back reproduces the
/// same samples on the same model file, settings, build and hardware. A model that draws random numbers in
/// more than one place - a sampler and a codec's noise, say - draws all of them from that one seed.
/// </para>
/// <para>
/// LONG TEXT IS THE CALLER'S TO SPLIT. Every model has a longest piece of audio it will write in one call,
/// and the models were trained on short utterances: split long text at sentence boundaries, synthesize each
/// piece with the same voice description, and join the samples. A call that reached its limit before the
/// model finished says so through <see cref="SpeechResult.FinishReason"/>.
/// </para>
/// <para>
/// ONE SYNTHESIS AT A TIME. A second call that arrives while one is running is refused with
/// <see cref="InferenceException"/> rather than queued; load a second instance to synthesize two at once.
/// Cancelling a call stops it at the next token or graph node and leaves the model ready for the next one.
/// </para>
/// <para>
/// Application code and tests can implement this interface themselves to stand in for a real model.
/// </para>
/// </remarks>
public interface ISpeechModel : IDisposable, IAsyncDisposable
{
    /// <summary>What the model is and what it accepts: its kind, its sample rate, its channels, its languages and tags.</summary>
    SpeechModelMetadata Metadata { get; }

    /// <summary>Turns text into audio.</summary>
    /// <param name="request">The text and how to speak it.</param>
    /// <param name="cancellationToken">A token to cancel the synthesis.</param>
    /// <returns>The audio, the seed used, why generation ended, and what it cost.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="request"/> is <see langword="null"/>.</exception>
    /// <exception cref="ArgumentException">
    /// The text is empty, a language the model does not accept was named, the text needs more room than the
    /// model was loaded with, or the text or the voice description holds something the model reserves.
    /// </exception>
    /// <exception cref="ArgumentOutOfRangeException">A value in <see cref="SpeechRequest.Options"/> is outside its range.</exception>
    /// <exception cref="NotSupportedException">A setting in <see cref="SpeechRequest.Options"/> that this model cannot honour was given.</exception>
    /// <exception cref="InferenceException">
    /// A synthesis is already running on this instance, the model could not be run, or it produced no audio.
    /// </exception>
    /// <exception cref="ObjectDisposedException">The model has been disposed.</exception>
    Task<SpeechResult> SynthesizeAsync(SpeechRequest request, CancellationToken cancellationToken = default);
}
