using System;
using System.Collections.Generic;
using CodeBrix.Ollama.ModelManager;

namespace SpeechModelTester.ModelManagement;

/// <summary>
/// Which setup prepares which model, one setup per model name.
/// </summary>
public sealed class ModelSetupRegistry
{
    /// <summary>
    /// The precision VoxCPM2 is exported at: the transformer stacks' linear layers as 8-bit block-quantized
    /// weights, everything else single precision. The route's own default, "fp32", writes a bundle of about
    /// 9.2 GB that a 16 GB machine cannot run; int8 is about 3.3 GB.
    /// </summary>
    public const string VoxCpm2Precision = "int8";

    private readonly Dictionary<string, IModelSetup> _setups = new Dictionary<string, IModelSetup>(StringComparer.Ordinal);

    /// <summary>
    /// Creates a registry from a set of setups.
    /// </summary>
    /// <param name="setups">The setups, at most one per model name.</param>
    /// <exception cref="ArgumentNullException">The set or one of its entries is <see langword="null"/>.</exception>
    /// <exception cref="ArgumentException">Two setups name the same model.</exception>
    public ModelSetupRegistry(IEnumerable<IModelSetup> setups)
    {
        ArgumentNullException.ThrowIfNull(setups);
        foreach (IModelSetup setup in setups)
        {
            ArgumentNullException.ThrowIfNull(setup, nameof(setups));
            if (!_setups.TryAdd(setup.ModelName, setup))
            {
                throw new ArgumentException("Two setups are registered for " + setup.ModelName + ".", nameof(setups));
            }
        }
    }

    /// <summary>Gets the names of the models a setup is registered for.</summary>
    public IReadOnlyCollection<string> ModelNames
    {
        get { return _setups.Keys; }
    }

    /// <summary>
    /// The setups the application ships: one per model in <see cref="SpeechModelCatalog"/>. A model whose setup
    /// is a list of conversions and exports is one <see cref="DerivedModelSetup"/> entry here; a model whose
    /// setup has not been written yet is a <see cref="PendingModelSetup"/>, which ends a run with "not
    /// implemented yet".
    /// </summary>
    /// <returns>The registry.</returns>
    public static ModelSetupRegistry CreateDefault()
    {
        return new ModelSetupRegistry(new IModelSetup[]
        {
            // Maya1: the speech model converted to GGUF for the native engine (the original checkpoint, its
            // tokenizer.json and llama3 rope scaling, read by the store's managed conversion), and the SNAC
            // 24 kHz decoder exported to ONNX for the managed interpreter (the store's managed SNAC route,
            // which writes snac_decoder.onnx and snac_decoder.json). Neither installs anything or runs Python.
            new DerivedModelSetup(
                SpeechModelCatalog.Maya1Name,
                new GgufConversionStep(ComponentRoles.SpeechModel, ComponentRoles.SpeechModelGguf),
                new OnnxExportStep(
                    ComponentRoles.AudioCodec,
                    ComponentRoles.AudioCodecOnnx,
                    ExportRoute.SnacDecoder,
                    "the SNAC 24 kHz decoder exported to ONNX")),

            // Qwen3-TTS VoiceDesign: the original checkpoint (talker, code predictor and the 12 Hz speech
            // tokenizer in speech_tokenizer/) converted by the store's managed conversion into ONE stored model
            // of two files - the qwen3tts talker as its weights file and the projector (code predictor and
            // code2wav decoder) as its projector layer. The architecture and the type (BF16) are read from the
            // checkpoint, exactly as for Maya1.
            new DerivedModelSetup(
                SpeechModelCatalog.Qwen3TtsVoiceDesignName,
                new GgufConversionStep(
                    ComponentRoles.SpeechModel,
                    ComponentRoles.SpeechModelGguf,
                    "Qwen3-TTS 1.7B VoiceDesign converted to GGUF (talker and projector)")),

            // VoxCPM2: the original checkpoint (model.safetensors and audiovae.pth) exported by the store's
            // managed VoxCPM2 route - seven graphs, voxcpm2.json and the tokenizer files - at int8, which is
            // what ModelRunner's VoxCPM2 speech model loads.
            new DerivedModelSetup(
                SpeechModelCatalog.VoxCpm2Name,
                new OnnxExportStep(
                    ComponentRoles.SpeechModel,
                    ComponentRoles.SpeechModelOnnx,
                    ExportRoute.VoxCpm2,
                    "VoxCPM2 exported to ONNX (" + VoxCpm2Precision + ")",
                    configure: options => options.Precision = VoxCpm2Precision))
        });
    }

    /// <summary>
    /// Finds the setup for a model.
    /// </summary>
    /// <param name="modelName">The model's name, as the catalogue spells it.</param>
    /// <returns>The setup, or <see langword="null"/> when none is registered.</returns>
    public IModelSetup Find(string modelName)
    {
        if (modelName == null)
        {
            return null;
        }

        return _setups.TryGetValue(modelName, out IModelSetup setup) ? setup : null;
    }
}
