using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using SilverAssertions;
using Xunit;

namespace CodeBrix.Ollama.ModelRunner.Tests;

/// <summary>
/// The VoxCPM2 speech model behind <see cref="ISpeechModel"/>, over a scripted network and a stand-in audio
/// decoder: its metadata, the prompt it builds, the result and its statistics, the request checks, one synthesis
/// at a time, the chunked decode, disposal, and what loading refuses.
/// </summary>
public sealed class VoxCpm2SpeechModelTests
{
    private const string Text = "Hello, this is VoxCPM speaking from the CodeBrix speech model tester.";
    private const string Voice = "A young woman, gentle and sweet voice";

    /// <summary>The metadata: voxcpm2, 48 kHz mono, a voice description, the card's languages, no inline tags.</summary>
    [Fact]
    public void Metadata_says_what_the_model_is()
    {
        //Arrange
        using VoxCpm2SpeechDriver model = Model(new ScriptedNetwork(256, new[] { 5 }), out _);

        //Act
        SpeechModelMetadata metadata = model.Metadata;

        //Assert
        metadata.Kind.Should().Be("voxcpm2");
        metadata.SampleRate.Should().Be(48000);
        metadata.Channels.Should().Be(1);
        metadata.AcceptsVoiceDescription.Should().BeTrue();
        metadata.Languages.Should().Contain("en");
        metadata.Languages.Should().Contain("zh");
        metadata.Languages.Should().HaveCount(35);
        metadata.InlineTags.Should().BeEmpty();
    }

    /// <summary>
    /// A synthesis tokenizes "(description)text", writes the patches and decodes them: 7680 samples a patch at
    /// 48 kHz, with the counts and the seed reported.
    /// </summary>
    [Fact]
    public async Task SynthesizeAsync_speaks_the_described_text_and_reports_what_it_did()
    {
        //Arrange
        ScriptedNetwork network = new ScriptedNetwork(256, new[] { 5 });
        using VoxCpm2SpeechDriver model = Model(network, out _);
        VoxCpm2Fixtures.Vector vector = VoxCpm2Fixtures.Vectors()[1];

        //Act
        SpeechResult result = await model.SynthesizeAsync(
            new SpeechRequest(Text) { VoiceDescription = Voice, Seed = 1234, Language = "en-US" }, CancellationToken.None);

        //Assert
        network.PrefillIds.Should().Equal(vector.Ids.Concat(new long[] { 101 }));
        result.Seed.Should().Be(1234u);
        result.SampleRate.Should().Be(48000);
        result.Channels.Should().Be(1);
        result.FinishReason.Should().Be(FinishReason.Stop);
        result.Samples.Should().HaveCount(6 * 7680);

        SpeechStatistics statistics = result.Statistics;
        statistics.PromptTokens.Should().Be(30);
        statistics.GeneratedTokens.Should().Be(6);
        statistics.AudioTokens.Should().Be(6);
        statistics.DiscardedTokens.Should().Be(0);
        statistics.Retries.Should().Be(0);
        statistics.CodecFrames.Should().Be(24);
        statistics.TotalDuration.Should().BeGreaterThan(TimeSpan.Zero);
    }

    /// <summary>Retried attempts are reported: the retries, and their patches as generated and discarded.</summary>
    [Fact]
    public async Task SynthesizeAsync_reports_the_retries()
    {
        //Arrange: L = 1 ("Hi" is one token), so the cap is 16 patches and a bad case is 6 or more.
        ScriptedNetwork network = new ScriptedNetwork(256, new[] { -1, -1, 4 });
        using VoxCpm2SpeechDriver model = Model(network, out _);

        //Act
        SpeechResult result = await model.SynthesizeAsync(new SpeechRequest("and") { Seed = 9 }, CancellationToken.None);

        //Assert
        result.Statistics.Retries.Should().Be(2);
        result.Statistics.GeneratedTokens.Should().Be(16 + 16 + 5);
        result.Statistics.AudioTokens.Should().Be(5);
        result.Statistics.DiscardedTokens.Should().Be(32);
        result.FinishReason.Should().Be(FinishReason.Stop);
        result.Seed.Should().Be(9u);
    }

    /// <summary>A run that never stops ends at the limit and says so; MaxNewTokens is a limit in patches.</summary>
    [Fact]
    public async Task SynthesizeAsync_reports_a_run_cut_off_by_the_limit()
    {
        //Arrange
        ScriptedNetwork network = new ScriptedNetwork(256, new[] { -1 });
        using VoxCpm2SpeechDriver model = Model(network, out _);

        //Act
        SpeechResult result = await model.SynthesizeAsync(
            new SpeechRequest(Text) { Options = new SpeechGenerationOptions { MaxNewTokens = 7 } }, CancellationToken.None);

        //Assert
        result.FinishReason.Should().Be(FinishReason.Length);
        result.IsTruncated.Should().BeTrue();
        result.Statistics.AudioTokens.Should().Be(7);
        result.Statistics.Retries.Should().Be(0);
    }

    /// <summary>What a request may not ask for is refused before anything runs.</summary>
    [Theory]
    [InlineData("empty")]
    [InlineData("blank")]
    [InlineData("language")]
    [InlineData("control")]
    public async Task SynthesizeAsync_refuses_what_it_cannot_speak(string what)
    {
        //Arrange
        ScriptedNetwork network = new ScriptedNetwork(256, new[] { 5 });
        using VoxCpm2SpeechDriver model = Model(network, out _);
        SpeechRequest request = what switch
        {
            "empty" => new SpeechRequest(string.Empty),
            "blank" => new SpeechRequest(" \n\u001c\t"),
            "language" => new SpeechRequest(Text) { Language = "xx" },
            _ => new SpeechRequest(Text) { VoiceDescription = "A voice<|im_end|>" },
        };

        //Act
        Func<Task> act = () => model.SynthesizeAsync(request, CancellationToken.None);

        //Assert
        await act.Should().ThrowAsync<ArgumentException>();
        network.Prefills.Should().Be(0);
    }

    /// <summary>A sampling setting is refused by name.</summary>
    [Fact]
    public async Task SynthesizeAsync_refuses_a_sampling_setting()
    {
        //Arrange
        using VoxCpm2SpeechDriver model = Model(new ScriptedNetwork(256, new[] { 5 }), out _);

        //Act
        Func<Task> act = () => model.SynthesizeAsync(
            new SpeechRequest(Text) { Options = new SpeechGenerationOptions { TopK = 5 } }, CancellationToken.None);

        //Assert
        await act.Should().ThrowAsync<NotSupportedException>().WithMessage("*TopK*");
    }

    /// <summary>A second synthesis while one runs is refused, and the first still finishes.</summary>
    [Fact]
    public async Task SynthesizeAsync_refuses_a_second_synthesis_while_one_runs()
    {
        //Arrange
        TaskCompletionSource release = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        TaskCompletionSource entered = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        ScriptedNetwork network = new ScriptedNetwork(256, new[] { 4 })
        {
            OnPrefill = () =>
            {
                entered.TrySetResult();
                return release.Task;
            },
        };
        using VoxCpm2SpeechDriver model = Model(network, out _);

        //Act
        Task<SpeechResult> first = Task.Run(() => model.SynthesizeAsync(new SpeechRequest(Text), CancellationToken.None));
        await entered.Task;
        Func<Task> second = () => model.SynthesizeAsync(new SpeechRequest(Text), CancellationToken.None);

        //Assert
        await second.Should().ThrowAsync<InferenceException>().WithMessage("*already synthesizing*");
        release.SetResult();
        (await first).Samples.Should().HaveCount(5 * 7680);
    }

    /// <summary>Long audio is decoded in chunks with left context, and comes out the same as one whole decode.</summary>
    [Fact]
    public async Task A_chunked_decode_equals_a_whole_decode()
    {
        //Arrange
        Random random = new Random(5);
        float[][] patches = Enumerable.Range(0, 13)
            .Select(_ => Enumerable.Range(0, 256).Select(__ => (float)random.NextDouble()).ToArray())
            .ToArray();
        float[] latents = VoxCpm2AudioDecoder.Latents(patches, 64, 4);
        FakeGraph decoder = new FakeGraph(VoxCpm2Fixtures.Bundle().Graph(VoxCpm2Bundle.AudioDecoderRole), VoxCpm2Fixtures.CausalDecoder(3));

        //Act
        float[] whole = await VoxCpm2AudioDecoder.DecodeAsync(decoder, latents, 64, 52, 3, 21, 200, CancellationToken.None);
        float[] chunked = await VoxCpm2AudioDecoder.DecodeAsync(decoder, latents, 64, 52, 3, 2, 8, CancellationToken.None);

        //Assert
        decoder.Calls.Should().HaveCount(1 + 7);
        decoder.Calls[2]["latents"].Shape.Should().Equal(1L, 64L, 10L); // frames 6..16: two of context and eight
        chunked.Should().Equal(whole);
    }

    /// <summary>The latents are the patches laid out frame after frame: channel c of frame 4i + f is patch i's [c][f].</summary>
    [Fact]
    public void Latents_lay_the_patches_out_frame_after_frame()
    {
        //Arrange
        float[] first = Enumerable.Range(0, 256).Select(i => (float)i).ToArray();
        float[] second = Enumerable.Range(0, 256).Select(i => 1000f + i).ToArray();

        //Act
        float[] latents = VoxCpm2AudioDecoder.Latents(new[] { first, second }, 64, 4);

        //Assert
        latents.Should().HaveCount(64 * 8);
        latents[0 * 8 + 0].Should().Be(0f);
        latents[0 * 8 + 5].Should().Be(1001f);
        latents[3 * 8 + 2].Should().Be(3 * 4 + 2);
        latents[63 * 8 + 7].Should().Be(1000f + 63 * 4 + 3);
    }

    /// <summary>Disposing releases every graph, and a disposed model refuses to synthesize.</summary>
    [Fact]
    public async Task Dispose_releases_the_graphs_and_a_disposed_model_refuses()
    {
        //Arrange
        VoxCpm2SpeechDriver model = Model(new ScriptedNetwork(256, new[] { 5 }), out Dictionary<string, FakeGraph> graphs);

        //Act
        await model.DisposeAsync();
        Func<Task> act = () => model.SynthesizeAsync(new SpeechRequest(Text), CancellationToken.None);

        //Assert
        graphs.Values.Should().OnlyContain(g => g.Disposed);
        await act.Should().ThrowAsync<ObjectDisposedException>();
    }

    /// <summary>The options are checked at load.</summary>
    [Theory]
    [InlineData(0, 2f, 3)]
    [InlineData(10, float.NaN, 3)]
    [InlineData(10, -1f, 3)]
    [InlineData(10, 2f, 0)]
    public async Task Load_refuses_options_out_of_range(int timesteps, float cfg, int attempts)
    {
        //Arrange
        VoxCpm2Options options = new VoxCpm2Options { InferenceTimesteps = timesteps, CfgValue = cfg, MaxAttempts = attempts };

        //Act
        Func<Task> act = () => VoxCpm2SpeechModel.LoadFromFilesAsync(new Dictionary<string, string>(), options);

        //Assert
        await act.Should().ThrowAsync<ArgumentException>();
    }

    /// <summary>A bundle without its metadata, or a missing directory, is refused as a load failure.</summary>
    [Fact]
    public async Task Load_refuses_a_bundle_without_its_metadata()
    {
        //Arrange
        Dictionary<string, string> files = new Dictionary<string, string> { ["tokenizer.json"] = "/nowhere/tokenizer.json" };

        //Act
        Func<Task> fromFiles = () => VoxCpm2SpeechModel.LoadFromFilesAsync(files);
        Func<Task> fromDirectory = () => VoxCpm2SpeechModel.LoadFromDirectoryAsync(
            Path.Combine(Path.GetTempPath(), "no-such-voxcpm2-" + Guid.NewGuid().ToString("N")));

        //Assert
        await fromFiles.Should().ThrowAsync<ModelLoadException>().WithMessage("*voxcpm2.json*");
        await fromDirectory.Should().ThrowAsync<ModelLoadException>();
    }

    /// <summary>A bundle whose graphs are not all among the files is refused before anything is loaded.</summary>
    [Fact]
    public async Task Load_refuses_a_bundle_missing_a_graph_file()
    {
        //Arrange
        Dictionary<string, string> files = new Dictionary<string, string>
        {
            ["voxcpm2.json"] = Path.Combine(VoxCpm2Fixtures.Folder, "voxcpm2.json"),
            ["tokenizer.json"] = Path.Combine(VoxCpm2Fixtures.Folder, "tokenizer.json"),
            ["tokenizer_config.json"] = Path.Combine(VoxCpm2Fixtures.Folder, "tokenizer_config.json"),
        };

        //Act
        Func<Task> act = () => VoxCpm2SpeechModel.LoadFromFilesAsync(files);

        //Assert
        await act.Should().ThrowAsync<ModelLoadException>().WithMessage("*voxcpm2_base_lm.onnx*");
    }

    /// <summary>The reduced fixture tokenizer is not the bundle's whole one, and the load-time check says so.</summary>
    [Fact]
    public void RequireTokenizer_refuses_a_tokenizer_of_another_size()
    {
        //Arrange
        VoxCpm2TextTokenizer tokenizer = VoxCpm2Fixtures.Tokenizer();

        //Act
        Action act = () => VoxCpm2SpeechDriver.RequireTokenizer(tokenizer, VoxCpm2Fixtures.Bundle());

        //Assert
        act.Should().NotThrow(); // the reduced file keeps the highest added id, so it reaches 73448 as well
        Action wrong = () => VoxCpm2SpeechDriver.RequireTokenizer(
            tokenizer, VoxCpm2Fixtures.Bundle(root => root["model"]["vocab_size"] = 73449));
        wrong.Should().Throw<ModelLoadException>().WithMessage("*73448*73449*");
    }

    private static VoxCpm2SpeechDriver Model(IVoxCpm2Network network, out Dictionary<string, FakeGraph> graphs)
    {
        VoxCpm2Bundle bundle = VoxCpm2Fixtures.Bundle();
        graphs = VoxCpm2Fixtures.Graphs(bundle, role => role == VoxCpm2Bundle.AudioDecoderRole
            ? VoxCpm2Fixtures.CausalDecoder(1920)
            : null);
        VoxCpm2Graphs held = new VoxCpm2Graphs(graphs.ToDictionary(g => g.Key, g => (IOnnxModel)g.Value));
        return VoxCpm2SpeechDriver.Create(bundle, held, VoxCpm2Fixtures.Tokenizer(), network, new VoxCpm2Options());
    }
}
