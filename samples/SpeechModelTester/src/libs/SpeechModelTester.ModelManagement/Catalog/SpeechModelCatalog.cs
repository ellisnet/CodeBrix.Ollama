using System;
using System.Collections.Generic;

namespace SpeechModelTester.ModelManagement;

/// <summary>
/// The speech models this application knows, each written down once with the ORIGINAL repositories its
/// publishers keep, pinned to a commit. Nothing here is a community conversion: every file comes from the
/// repository of the organization that published the model.
/// </summary>
/// <remarks>
/// <para>
/// The commits are the head of each repository's <c>main</c> branch as the Hub's own API reported it
/// (<c>https://huggingface.co/api/models/&lt;repository&gt;</c>, the <c>sha</c> member) on 2026-11-30, and
/// the sizes, file counts and licences are what the Hub listed for those commits. To move a model to a
/// newer commit, change its pin here: the new commit is a new name in the store, and the old files stay
/// where they are until they are deleted.
/// </para>
/// <para>
/// Model names are compared exactly, case and all: <c>maya1</c> is a model and <c>Maya1</c> is not.
/// </para>
/// </remarks>
public static class SpeechModelCatalog
{
    /// <summary>The name a settings file uses for Maya1.</summary>
    public const string Maya1Name = "maya1";

    /// <summary>The name a settings file uses for Qwen3-TTS 1.7B VoiceDesign.</summary>
    public const string Qwen3TtsVoiceDesignName = "qwen3-tts-voicedesign";

    /// <summary>The name a settings file uses for VoxCPM2.</summary>
    public const string VoxCpm2Name = "voxcpm2";

    /// <summary>Maya1's speech model: a Llama-architecture model that writes SNAC audio codes.</summary>
    public static readonly PinnedRepository Maya1SpeechModel = new PinnedRepository(
        "maya-research/maya1",
        "b1b9b38ca9decbfcfd6c98ea93dd502bfd0f9572",
        ComponentRoles.SpeechModel,
        "Maya1 speech model, Llama architecture, writes SNAC codes",
        "apache-2.0",
        6_658_527_228L,
        19);

    /// <summary>The 24 kHz SNAC audio codec whose decoder turns Maya1's codes into audio.</summary>
    public static readonly PinnedRepository Snac24Khz = new PinnedRepository(
        "hubertsiuzdak/snac_24khz",
        "d73ad176a12188fcf4f360ba3bf2c2fbbe8f58ec",
        ComponentRoles.AudioCodec,
        "SNAC 24 kHz audio codec",
        "mit",
        79_492_441L,
        4);

    /// <summary>
    /// Qwen3-TTS 1.7B VoiceDesign: the speech model and, in its <c>speech_tokenizer</c> folder, the
    /// 12 Hz speech tokenizer that decodes it, both in one repository.
    /// </summary>
    public static readonly PinnedRepository Qwen3TtsVoiceDesignSpeechModel = new PinnedRepository(
        "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
        "5ecdb67327fd37bb2e042aab12ff7391903235d3",
        ComponentRoles.SpeechModel,
        "Qwen3-TTS 1.7B VoiceDesign with its 12 Hz speech tokenizer",
        "apache-2.0",
        4_520_163_832L,
        13);

    /// <summary>
    /// VoxCPM2: the speech model and its audio VAE (<c>audiovae.pth</c>), both in one repository. The
    /// repository also holds the publisher's own tokenizer code, <c>tokenization_voxcpm2.py</c>, which is
    /// stored as a file like any other and never run.
    /// </summary>
    public static readonly PinnedRepository VoxCpm2SpeechModel = new PinnedRepository(
        "openbmb/VoxCPM2",
        "7936080b41163874f38610f46f438e2c0757f9fd",
        ComponentRoles.SpeechModel,
        "VoxCPM2 speech model with its audio VAE",
        "apache-2.0",
        4_960_731_830L,
        9);

    private static readonly SpeechModelDefinition Maya1Definition = new SpeechModelDefinition(
        Maya1Name,
        "Maya1",
        "Maya Research",
        false,
        new[] { Maya1SpeechModel, Snac24Khz });

    private static readonly SpeechModelDefinition Qwen3TtsVoiceDesignDefinition = new SpeechModelDefinition(
        Qwen3TtsVoiceDesignName,
        "Qwen3-TTS 1.7B VoiceDesign",
        "Qwen",
        true,
        new[] { Qwen3TtsVoiceDesignSpeechModel });

    private static readonly SpeechModelDefinition VoxCpm2Definition = new SpeechModelDefinition(
        VoxCpm2Name,
        "VoxCPM2",
        "OpenBMB",
        false,
        new[] { VoxCpm2SpeechModel });

    private static readonly IReadOnlyList<SpeechModelDefinition> AllDefinitions = Array.AsReadOnly(new[]
    {
        Maya1Definition,
        Qwen3TtsVoiceDesignDefinition,
        VoxCpm2Definition
    });

    private static readonly IReadOnlyList<string> AllNames = Array.AsReadOnly(new[]
    {
        Maya1Name,
        Qwen3TtsVoiceDesignName,
        VoxCpm2Name
    });

    /// <summary>Gets Maya1: <c>maya-research/maya1</c> and the SNAC 24 kHz codec it writes codes for.</summary>
    public static SpeechModelDefinition Maya1
    {
        get { return Maya1Definition; }
    }

    /// <summary>Gets Qwen3-TTS 1.7B VoiceDesign: <c>Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign</c>.</summary>
    public static SpeechModelDefinition Qwen3TtsVoiceDesign
    {
        get { return Qwen3TtsVoiceDesignDefinition; }
    }

    /// <summary>Gets VoxCPM2: <c>openbmb/VoxCPM2</c>.</summary>
    public static SpeechModelDefinition VoxCpm2
    {
        get { return VoxCpm2Definition; }
    }

    /// <summary>Gets every model, in the order a person is shown them.</summary>
    public static IReadOnlyList<SpeechModelDefinition> All
    {
        get { return AllDefinitions; }
    }

    /// <summary>Gets the name of every model, in the order a person is shown them.</summary>
    public static IReadOnlyList<string> Names
    {
        get { return AllNames; }
    }

    /// <summary>
    /// Finds a model by the name a settings file uses, exactly as it is spelled.
    /// </summary>
    /// <param name="name">The name, which may be <see langword="null"/>.</param>
    /// <param name="model">The model, or <see langword="null"/> when there is none by that name.</param>
    /// <returns><see langword="true"/> when the model was found.</returns>
    public static bool TryFind(string name, out SpeechModelDefinition model)
    {
        foreach (SpeechModelDefinition candidate in AllDefinitions)
        {
            if (string.Equals(candidate.Name, name, StringComparison.Ordinal))
            {
                model = candidate;
                return true;
            }
        }

        model = null;
        return false;
    }

    /// <summary>
    /// Finds a model by the name a settings file uses, exactly as it is spelled.
    /// </summary>
    /// <param name="name">The name.</param>
    /// <returns>The model.</returns>
    /// <exception cref="ArgumentException">There is no model by that name.</exception>
    public static SpeechModelDefinition Find(string name)
    {
        if (TryFind(name, out SpeechModelDefinition model))
        {
            return model;
        }

        throw new ArgumentException(
            "There is no speech model called '" + name + "'; the models are " + string.Join(", ", AllNames) + ".",
            nameof(name));
    }
}
