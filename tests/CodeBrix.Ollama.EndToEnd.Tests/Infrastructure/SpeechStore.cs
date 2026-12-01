using System;
using System.Collections.Generic;
using System.IO;
using System.Threading;
using System.Threading.Tasks;
using CodeBrix.Ollama.ModelManager;

namespace CodeBrix.Ollama.EndToEnd.Tests;

/// <summary>
/// The store the speech tests read their models out of, and where they leave what they synthesize. Nothing here
/// downloads or converts anything: the store is one a maintainer already filled, named by
/// <see cref="TestGates.SpeechStoreDirectory"/>.
/// </summary>
public static class SpeechStore
{
    /// <summary>The Maya1 GGUF the store's checkpoint conversion wrote.</summary>
    public const string Maya1Gguf = "hf.co/maya-research/maya1:gguf";

    /// <summary>The SNAC 24 kHz checkpoint as its publisher ships it.</summary>
    public const string SnacCheckpoint = "hf.co/hubertsiuzdak/snac_24khz";

    /// <summary>The SNAC 24 kHz decoder the store's managed export wrote.</summary>
    public const string SnacDecoder = "hf.co/hubertsiuzdak/snac_24khz:onnx";

    /// <summary>
    /// Qwen3-TTS 1.7B VoiceDesign as the store's checkpoint conversion wrote it: one model whose <c>ModelPath</c> is
    /// the talker GGUF and whose <c>ProjectorPaths[0]</c> is the gen-only projector (code predictor and code2wav).
    /// </summary>
    public const string Qwen3TtsVoiceDesign =
        "hf.co/Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign:5ecdb67327fd37bb2e042aab12ff7391903235d3-gguf";

    /// <summary>Qwen3-TTS 1.7B Base, converted the same way; its projector keeps the speaker and reference encoders.</summary>
    public const string Qwen3TtsBase =
        "hf.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base:fd4b254389122332181a7c3db7f27e918eec64e3-gguf";

    /// <summary>The store's folder.</summary>
    /// <returns>The folder <see cref="TestGates.SpeechStoreDirectory"/> names.</returns>
    /// <exception cref="InvalidOperationException">The variable is not set.</exception>
    public static string Directory()
    {
        string value = Environment.GetEnvironmentVariable(TestGates.SpeechStoreDirectory);
        if (string.IsNullOrWhiteSpace(value))
        {
            throw new InvalidOperationException(
                "Set " + TestGates.SpeechStoreDirectory + " to the model store holding the speech models (Maya1 and SNAC, Qwen3-TTS).");
        }

        return Path.GetFullPath(value.Trim());
    }

    /// <summary>Opens the store.</summary>
    /// <returns>The store. The caller disposes it.</returns>
    public static ModelStore Open() => new ModelStore(new ModelStoreOptions { StoreDirectory = Directory() });

    /// <summary>Where the synthesized audio is left: the output variable's folder, or the store's <c>tmp/maya1-live</c>.</summary>
    /// <returns>The folder, created.</returns>
    public static string OutputDirectory() => OutputDirectory("maya1-live");

    /// <summary>Where one model's synthesized audio is left: the output variable's folder, or the store's <c>tmp/{name}</c>.</summary>
    /// <param name="name">The folder under the store's <c>tmp</c>, such as <c>qwen3tts-live</c>.</param>
    /// <returns>The folder, created.</returns>
    public static string OutputDirectory(string name)
    {
        string value = Environment.GetEnvironmentVariable(TestGates.SpeechOutputDirectory);
        string folder = string.IsNullOrWhiteSpace(value)
            ? Path.Combine(Directory(), "tmp", name)
            : Path.GetFullPath(value.Trim());

        System.IO.Directory.CreateDirectory(folder);
        return folder;
    }

    /// <summary>A bundle's files as (logical name to blob path) pairs, which is what the runner's loaders take.</summary>
    /// <param name="store">The store.</param>
    /// <param name="name">The bundle.</param>
    /// <param name="cancellationToken">A token to cancel the work.</param>
    /// <returns>The pairs.</returns>
    public static async Task<Dictionary<string, string>> FilesAsync(
        ModelStore store, string name, CancellationToken cancellationToken)
    {
        ResolvedModel resolved = await store.ResolveAsync(name, cancellationToken).ConfigureAwait(false);
        Dictionary<string, string> files = new Dictionary<string, string>(StringComparer.Ordinal);
        foreach (ResolvedFile file in resolved.Files) files[file.Name] = file.BlobPath;
        return files;
    }
}
