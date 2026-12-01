using System;
using System.Collections.Generic;

namespace SpeechModelTester.ModelRunning;

/// <summary>
/// Which loader loads which model, one loader per model name.
/// </summary>
public sealed class SpeechSynthesizerRegistry
{
    private readonly Dictionary<string, ISpeechSynthesizerLoader> _loaders =
        new Dictionary<string, ISpeechSynthesizerLoader>(StringComparer.Ordinal);

    /// <summary>
    /// Creates a registry from a set of loaders.
    /// </summary>
    /// <param name="loaders">The loaders, at most one per model name.</param>
    /// <exception cref="ArgumentNullException">The set or one of its entries is <see langword="null"/>.</exception>
    /// <exception cref="ArgumentException">Two loaders name the same model.</exception>
    public SpeechSynthesizerRegistry(IEnumerable<ISpeechSynthesizerLoader> loaders)
    {
        ArgumentNullException.ThrowIfNull(loaders);
        foreach (ISpeechSynthesizerLoader loader in loaders)
        {
            ArgumentNullException.ThrowIfNull(loader, nameof(loaders));
            if (!_loaders.TryAdd(loader.ModelName, loader))
            {
                throw new ArgumentException("Two loaders are registered for " + loader.ModelName + ".", nameof(loaders));
            }
        }
    }

    /// <summary>Gets the names of the models a loader is registered for.</summary>
    public IReadOnlyCollection<string> ModelNames
    {
        get { return _loaders.Keys; }
    }

    /// <summary>
    /// The loaders the application ships: one per model in <see cref="KnownSpeechModels"/>. A model that
    /// ModelRunner runs through its ISpeechModel contract is a <see cref="SpeechModelLoader"/> over a factory
    /// of its own - one entry here; a model whose runner has not been written yet is a
    /// <see cref="PendingSpeechSynthesizerLoader"/>.
    /// </summary>
    /// <returns>The registry.</returns>
    public static SpeechSynthesizerRegistry CreateDefault()
    {
        return new SpeechSynthesizerRegistry(new ISpeechSynthesizerLoader[]
        {
            Maya1SynthesizerFactory.CreateLoader(),
            Qwen3TtsSynthesizerFactory.CreateLoader(),
            VoxCpm2SynthesizerFactory.CreateLoader()
        });
    }

    /// <summary>
    /// Finds the loader for a model.
    /// </summary>
    /// <param name="modelName">The model's name.</param>
    /// <returns>The loader, or <see langword="null"/> when none is registered.</returns>
    public ISpeechSynthesizerLoader Find(string modelName)
    {
        if (modelName == null)
        {
            return null;
        }

        return _loaders.TryGetValue(modelName, out ISpeechSynthesizerLoader loader) ? loader : null;
    }
}
