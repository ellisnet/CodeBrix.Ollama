using System;
using System.Threading;
using System.Threading.Tasks;
using CodeBrix.Ollama.ModelRunner;

namespace SpeechModelTester.ModelRunning;

/// <summary>
/// Maya1's part of loading: which of its files go where. Everything else - the request, the result, the
/// failures - is <see cref="SpeechModelLoader"/>'s, which is the same for every model.
/// </summary>
/// <remarks>
/// Maya1 is the GGUF the one-time setup converted from maya-research/maya1 (the
/// <see cref="KnownSpeechModels.SpeechModelGgufRole"/> part, by its weights file) and the SNAC 24 kHz
/// decoder the setup exported to ONNX (the <see cref="KnownSpeechModels.AudioCodecOnnxRole"/> part, by its
/// publisher's names - <c>snac_decoder.json</c> and the graph it names - against the blobs they live in),
/// loaded with <see cref="Maya1SpeechModel.LoadFromFilesAsync"/> and the defaults of
/// <see cref="Maya1Options"/>: a 4096-token context, the engine's own choice of threads and accelerator.
/// Maya1 speaks English only and the settings file's "language" is not passed to it.
/// </remarks>
public static class Maya1SynthesizerFactory
{
    /// <summary>The file of the SNAC bundle that describes the graph; the loader finds the graph through it.</summary>
    public const string SnacDescriptorFile = "snac_decoder.json";

    /// <summary>
    /// Maya1's loader: <see cref="SpeechModelLoader"/> over <see cref="LoadAsync"/>.
    /// </summary>
    /// <returns>The loader.</returns>
    public static SpeechModelLoader CreateLoader()
    {
        return new SpeechModelLoader(KnownSpeechModels.Maya1, LoadAsync, passesLanguage: false);
    }

    /// <summary>
    /// Loads Maya1 from its prepared files.
    /// </summary>
    /// <param name="files">The prepared files: a GGUF speech model and a SNAC decoder bundle.</param>
    /// <param name="cancellationToken">A token that cancels the load.</param>
    /// <returns>The loaded model.</returns>
    /// <exception cref="SpeechRunningException">
    /// <see cref="SpeechRunningFailure.MissingFiles"/>: a part, the GGUF weights file or the SNAC descriptor is
    /// not among the files.
    /// </exception>
    /// <exception cref="ModelLoadException">Either piece is unreadable, or is not what Maya1 needs.</exception>
    public static Task<ISpeechModel> LoadAsync(SpeechModelFiles files, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(files);

        SpeechModelComponent speech = files.RequireComponent(KnownSpeechModels.SpeechModelGgufRole);
        if (string.IsNullOrWhiteSpace(speech.ModelPath))
        {
            throw new SpeechRunningException(
                speech.Name + " is not a GGUF model: the store gave no weights file for it.",
                SpeechRunningFailure.MissingFiles);
        }

        SpeechModelComponent codec = files.RequireComponent(KnownSpeechModels.AudioCodecOnnxRole);
        codec.RequireFile(SnacDescriptorFile);

        return Maya1SpeechModel.LoadFromFilesAsync(speech.ModelPath, codec.Files, new Maya1Options(), cancellationToken);
    }
}
