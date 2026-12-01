using System.Text;

namespace SpeechModelTester.ModelManagement.Tests;

/// <summary>
/// A two-repository speech model a few hundred bytes large - a "speech model" and an "audio codec", like
/// Maya1's - with an in-memory Hub that serves both, so that a real store can obtain it end to end.
/// </summary>
internal static class TinySpeechModel
{
    /// <summary>The speech model's repository.</summary>
    public const string SpeechRepository = "test-org/tiny-speech";

    /// <summary>The commit the speech model is pinned to.</summary>
    public const string SpeechCommit = "0123456789abcdef0123456789abcdef01234567";

    /// <summary>The codec's repository.</summary>
    public const string CodecRepository = "test-org/tiny-codec";

    /// <summary>The commit the codec is pinned to.</summary>
    public const string CodecCommit = "89abcdef0123456789abcdef0123456789abcdef";

    /// <summary>The bytes of the speech model's weights.</summary>
    public static readonly byte[] SpeechWeights = Encoding.ASCII.GetBytes("tiny speech weights, not a real model");

    /// <summary>The bytes of the codec's weights.</summary>
    public static readonly byte[] CodecWeights = Encoding.ASCII.GetBytes("tiny codec weights");

    /// <summary>The speech model's pin.</summary>
    public static PinnedRepository Speech { get; } = new PinnedRepository(
        SpeechRepository, SpeechCommit, ComponentRoles.SpeechModel, "tiny speech model", "apache-2.0", 0L, 3);

    /// <summary>The codec's pin.</summary>
    public static PinnedRepository Codec { get; } = new PinnedRepository(
        CodecRepository, CodecCommit, ComponentRoles.AudioCodec, "tiny audio codec", "mit", 0L, 2);

    /// <summary>The model, the speech model first.</summary>
    public static SpeechModelDefinition Model { get; } = new SpeechModelDefinition(
        "tiny-speech", "Tiny Speech", "Test Org", false, new[] { Speech, Codec });

    /// <summary>
    /// A Hub that serves both repositories at their pinned commits.
    /// </summary>
    /// <returns>The Hub.</returns>
    public static InMemoryHubHandler CreateHub()
    {
        var hub = new InMemoryHubHandler();

        hub.AddRepository(SpeechRepository, SpeechCommit, "apache-2.0");
        hub.AddTextFile(SpeechRepository, "config.json", "{\"architectures\":[\"LlamaForCausalLM\"]}");
        hub.AddTextFile(SpeechRepository, "tokenizer/tokenizer.json", "{\"model\":{}}");
        hub.AddFile(SpeechRepository, "model.safetensors", SpeechWeights, true);

        hub.AddRepository(CodecRepository, CodecCommit, "mit");
        hub.AddTextFile(CodecRepository, "config.json", "{\"sampling_rate\":24000}");
        hub.AddFile(CodecRepository, "pytorch_model.bin", CodecWeights, true);

        return hub;
    }
}
