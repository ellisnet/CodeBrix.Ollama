using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using SilverAssertions;
using Xunit;

namespace CodeBrix.Ollama.ModelRunner.Tests;

/// <summary>
/// The SNAC decoder bundle and its wrapper: the metadata the store's export writes, what is refused in it, the
/// codes held to their range before a graph that would wrap a negative index ever sees them, the noise filled
/// from the seed, and Maya1's own requirements of the codec and of its output.
/// </summary>
/// <remarks>
/// The graph here is a stand-in that records what it is given and hands back silence of the promised length:
/// what the real graph computes is held to a plain reference implementation, on synthetic and on the published
/// weights, by the end-to-end project.
/// </remarks>
public sealed class SnacDecoderTests
{
    /// <summary>The metadata the store's export writes for hubertsiuzdak/snac_24khz, as it is in the store.</summary>
    internal const string Snac24kHzJson = """
        {
          "format": "codebrix.snac-decoder.v1",
          "kind": "snac-decoder",
          "graph": "snac_decoder.onnx",
          "opset": 17,
          "sampling_rate": 24000,
          "hop_length": 512,
          "latent_dim": 768,
          "codebook_size": 4096,
          "codebook_dim": 8,
          "vq_strides": [4, 2, 1],
          "decoder_dim": 1024,
          "decoder_rates": [8, 8, 4, 2],
          "noise": true,
          "depthwise": true,
          "length_symbol": "T0",
          "latent_per_t0": 4,
          "inputs": [
            { "name": "codes_0", "type": "int64", "dims": [1, "T0"], "length_per_t0": 1, "quantizer": 0, "stride": 4, "minimum": 0, "maximum": 4095 },
            { "name": "codes_1", "type": "int64", "dims": [1, "2*T0"], "length_per_t0": 2, "quantizer": 1, "stride": 2, "minimum": 0, "maximum": 4095 },
            { "name": "codes_2", "type": "int64", "dims": [1, "4*T0"], "length_per_t0": 4, "quantizer": 2, "stride": 1, "minimum": 0, "maximum": 4095 },
            { "name": "noise_0", "type": "float32", "dims": [1, 1, "32*T0"], "length_per_t0": 32, "length_per_n": 8, "block": 0, "distribution": "standard_normal" },
            { "name": "noise_1", "type": "float32", "dims": [1, 1, "256*T0"], "length_per_t0": 256, "length_per_n": 64, "block": 1, "distribution": "standard_normal" },
            { "name": "noise_2", "type": "float32", "dims": [1, 1, "1024*T0"], "length_per_t0": 1024, "length_per_n": 256, "block": 2, "distribution": "standard_normal" },
            { "name": "noise_3", "type": "float32", "dims": [1, 1, "2048*T0"], "length_per_t0": 2048, "length_per_n": 512, "block": 3, "distribution": "standard_normal" }
          ],
          "outputs": [
            { "name": "audio", "type": "float32", "dims": [1, 1, "2048*T0"], "length_per_t0": 2048, "length_per_n": 512 }
          ],
          "noise_length_per_n": [8, 64, 256, 512]
        }
        """;

    /// <summary>The store's metadata reads as the contract says.</summary>
    [Fact]
    public void Parse_reads_the_stores_metadata()
    {
        //Arrange and act
        SnacDecoderBundle bundle = SnacDecoderBundle.Parse(Snac24kHzJson, "snac_decoder.json");

        //Assert
        bundle.GraphFileName.Should().Be("snac_decoder.onnx");
        bundle.SamplingRate.Should().Be(24000);
        bundle.HopLength.Should().Be(512);
        bundle.CodebookSize.Should().Be(4096);
        bundle.AudioOutputName.Should().Be("audio");
        bundle.AudioPerT0.Should().Be(2048L);
        bundle.Codes.Select(c => c.Name).Should().Equal("codes_0", "codes_1", "codes_2");
        bundle.Codes.Select(c => c.LengthPerT0).Should().Equal(1L, 2L, 4L);
        bundle.Codes.Should().OnlyContain(c => c.Minimum == 0 && c.Maximum == 4095 && !c.IsNoise);
        bundle.Noise.Select(n => n.Name).Should().Equal("noise_0", "noise_1", "noise_2", "noise_3");
        bundle.Noise.Select(n => n.LengthPerT0).Should().Equal(32L, 256L, 1024L, 2048L);
    }

    /// <summary>Each inconsistency in the metadata is refused, saying what it is.</summary>
    [Theory]
    [InlineData("\"codebrix.snac-decoder.v1\"", "\"codebrix.snac-decoder.v2\"", "format")]
    [InlineData("\"distribution\": \"standard_normal\" },\n    { \"name\": \"noise_1\"", "\"distribution\": \"uniform\" },\n    { \"name\": \"noise_1\"", "uniform")]
    [InlineData("\"maximum\": 4095 },\n    { \"name\": \"codes_1\"", "\"maximum\": 4096 },\n    { \"name\": \"codes_1\"", "codebook")]
    [InlineData("\"quantizer\": 1,", "\"quantizer\": 5,", "gap")]
    [InlineData("\"length_per_t0\": 2048, \"length_per_n\": 512 }\n  ]", "\"length_per_t0\": 1024, \"length_per_n\": 512 }\n  ]", "hop_length")]
    [InlineData("\"name\": \"codes_2\", \"type\": \"int64\"", "\"name\": \"codes_2\", \"type\": \"int32\"", "int32")]
    public void Parse_refuses_inconsistent_metadata(string find, string replace, string expected)
    {
        //Arrange
        string json = Normalize(Snac24kHzJson);
        json.Should().Contain(Normalize(find));
        string broken = json.Replace(Normalize(find), Normalize(replace));
        Action act = () => SnacDecoderBundle.Parse(broken, "broken.json");

        //Act and assert
        act.Should().Throw<ModelLoadException>().Which.Message.Should().Contain(expected);
    }

    /// <summary>Text that is not JSON is a load problem, not a parser's exception.</summary>
    [Fact]
    public void Parse_refuses_text_that_is_not_json()
    {
        //Arrange
        Action act = () => SnacDecoderBundle.Parse("{ not json", "bad.json");

        //Act and assert
        act.Should().Throw<ModelLoadException>().Which.Message.Should().Contain("bad.json");
    }

    /// <summary>Codes outside the codebook - negative ones above all, which Gather would wrap - are refused.</summary>
    [Theory]
    [InlineData(-1)]
    [InlineData(4096)]
    public void CheckCodes_refuses_a_code_outside_the_codebook(long code)
    {
        //Arrange
        SnacDecoderBundle bundle = SnacDecoderBundle.Parse(Snac24kHzJson, "snac_decoder.json");
        long[][] codes = Codes(2);
        codes[2][5] = code;
        Action act = () => bundle.CheckCodes(codes);

        //Act and assert
        act.Should().Throw<ArgumentOutOfRangeException>().Which.Message.Should().Contain("level 2");
    }

    /// <summary>Levels of the wrong number or length are refused.</summary>
    [Fact]
    public void CheckCodes_refuses_levels_of_the_wrong_shape()
    {
        //Arrange
        SnacDecoderBundle bundle = SnacDecoderBundle.Parse(Snac24kHzJson, "snac_decoder.json");
        Action tooFew = () => bundle.CheckCodes(new[] { new long[1], new long[2] });
        Action wrongLength = () => bundle.CheckCodes(new[] { new long[2], new long[4], new long[7] });
        Action empty = () => bundle.CheckCodes(new[] { new long[0], new long[0], new long[0] });

        //Act and assert
        tooFew.Should().Throw<ArgumentException>();
        wrongLength.Should().Throw<ArgumentException>().Which.Message.Should().Contain("Level 2");
        empty.Should().Throw<ArgumentException>();
    }

    /// <summary>
    /// The inputs are the codes as [1, L] and every noise input as [1, 1, L], filled block by block from the
    /// seed - so the noise is exactly the seed's stream, in order.
    /// </summary>
    [Fact]
    public void BuildInputs_shapes_the_codes_and_fills_the_noise_from_the_stream()
    {
        //Arrange
        SnacDecoderBundle bundle = SnacDecoderBundle.Parse(Snac24kHzJson, "snac_decoder.json");
        long[][] codes = Codes(3);
        float[] expected = new float[(32 + 256 + 1024 + 2048) * 3];
        new SpeechNoise(5).Fill(expected);

        //Act
        (Dictionary<string, OnnxTensor> inputs, long t0) = bundle.BuildInputs(codes, new SpeechNoise(5));

        //Assert
        t0.Should().Be(3L);
        inputs.Should().HaveCount(7);
        inputs["codes_0"].Shape.Should().Equal(1L, 3L);
        inputs["codes_1"].Shape.Should().Equal(1L, 6L);
        inputs["codes_2"].Shape.Should().Equal(1L, 12L);
        inputs["codes_2"].Int64s.Should().BeSameAs(codes[2]);
        inputs["noise_0"].Shape.Should().Equal(1L, 1L, 96L);
        inputs["noise_3"].Shape.Should().Equal(1L, 1L, 6144L);

        float[] drawn = inputs["noise_0"].Floats
            .Concat(inputs["noise_1"].Floats)
            .Concat(inputs["noise_2"].Floats)
            .Concat(inputs["noise_3"].Floats)
            .ToArray();
        drawn.Should().Equal(expected);
    }

    /// <summary>The wrapper runs the graph with those inputs and hands back the audio it promises.</summary>
    [Fact]
    public async Task DecodeAsync_runs_the_graph_and_returns_the_promised_audio()
    {
        //Arrange
        SnacDecoderBundle bundle = SnacDecoderBundle.Parse(Snac24kHzJson, "snac_decoder.json");
        RecordingGraph graph = new RecordingGraph(bundle, 2048);
        await using SnacDecoder decoder = SnacDecoder.Wrap(bundle, graph);

        //Act
        float[] first = await decoder.DecodeAsync(Codes(2), 9, TestContext.Current.CancellationToken);
        IReadOnlyDictionary<string, OnnxTensor> firstInputs = graph.LastInputs;
        float[] second = await decoder.DecodeAsync(Codes(2), 9, TestContext.Current.CancellationToken);

        //Assert
        first.Should().HaveCount(4096);
        second.Should().HaveCount(4096);
        graph.LastInputs["noise_3"].Floats.Should().Equal(firstInputs["noise_3"].Floats);
        graph.Runs.Should().Be(2);
    }

    /// <summary>A graph that writes more or less audio than promised is an inference problem, not silently trimmed.</summary>
    [Fact]
    public async Task DecodeAsync_refuses_audio_of_the_wrong_length()
    {
        //Arrange
        SnacDecoderBundle bundle = SnacDecoderBundle.Parse(Snac24kHzJson, "snac_decoder.json");
        await using SnacDecoder decoder = SnacDecoder.Wrap(bundle, new RecordingGraph(bundle, 2000));
        Func<Task> act = () => decoder.DecodeAsync(Codes(1), 9, TestContext.Current.CancellationToken);

        //Act and assert
        (await act.Should().ThrowAsync<InferenceException>()).Which.Message.Should().Contain("2048");
    }

    /// <summary>A graph that does not declare what its metadata describes is refused, and released.</summary>
    [Fact]
    public void Wrap_refuses_a_graph_that_is_not_the_one_described()
    {
        //Arrange
        SnacDecoderBundle bundle = SnacDecoderBundle.Parse(Snac24kHzJson, "snac_decoder.json");
        RecordingGraph graph = new RecordingGraph(bundle, 2048, dropInput: "noise_2");
        Action act = () => SnacDecoder.Wrap(bundle, graph);

        //Act and assert
        act.Should().Throw<ModelLoadException>().Which.Message.Should().Contain("noise_2");
        graph.Disposed.Should().BeTrue();
    }

    /// <summary>Maya1 accepts the 24 kHz SNAC decoder.</summary>
    [Fact]
    public void Maya1_accepts_the_24_kHz_codec()
    {
        //Arrange
        SnacDecoderBundle bundle = SnacDecoderBundle.Parse(Snac24kHzJson, "snac_decoder.json");
        Action act = () => Maya1SpeechDriver.RequireCodec(bundle);

        //Act and assert
        act.Should().NotThrow();
    }

    /// <summary>Maya1 refuses another configuration of SNAC, naming what differs.</summary>
    [Fact]
    public void Maya1_refuses_another_configuration_of_the_codec()
    {
        //Arrange
        string json = Normalize(Snac24kHzJson).Replace("\"sampling_rate\": 24000", "\"sampling_rate\": 32000");
        SnacDecoderBundle bundle = SnacDecoderBundle.Parse(json, "snac_decoder.json");
        Action act = () => Maya1SpeechDriver.RequireCodec(bundle);

        //Act and assert
        act.Should().Throw<ModelLoadException>().Which.Message.Should().Contain("32000");
    }

    /// <summary>The card's batch path drops the first frame's worth of samples, but only from more than one frame.</summary>
    [Fact]
    public void Maya1_trims_the_warm_up_samples_only_from_more_than_one_frame()
    {
        //Arrange
        float[] two = Enumerable.Range(0, 4096).Select(i => (float)i).ToArray();
        float[] one = new float[2048];

        //Act
        float[] trimmedTwo = Maya1SpeechDriver.Trim(two);
        float[] trimmedOne = Maya1SpeechDriver.Trim(one);

        //Assert
        trimmedTwo.Should().HaveCount(2048);
        trimmedTwo[0].Should().Be(2048f);
        trimmedOne.Should().BeSameAs(one);
    }

    private static long[][] Codes(int frames)
    {
        long[][] codes = { new long[frames], new long[2 * frames], new long[4 * frames] };
        for (int q = 0; q < codes.Length; q++)
        {
            for (int i = 0; i < codes[q].Length; i++) codes[q][i] = (q * 1000 + i * 37) % 4096;
        }

        return codes;
    }

    private static string Normalize(string text) => text.Replace("\r\n", "\n");

    /// <summary>A stand-in graph: declares what the bundle describes, records its inputs, and writes silence.</summary>
    private sealed class RecordingGraph : IOnnxModel
    {
        private readonly long samplesPerT0;

        internal RecordingGraph(SnacDecoderBundle bundle, long samplesPerT0, string dropInput = null)
        {
            this.samplesPerT0 = samplesPerT0;
            List<OnnxValueMetadata> inputs = new List<OnnxValueMetadata>();
            foreach (SnacDecoderInput input in bundle.Codes.Concat(bundle.Noise))
            {
                if (input.Name == dropInput) continue;
                inputs.Add(new OnnxValueMetadata(input.Name,
                    input.IsNoise ? OnnxElementType.Float : OnnxElementType.Int64, Array.Empty<OnnxDimension>()));
            }

            Metadata = new OnnxModelMetadata("stand-in", null, null, 8, Array.Empty<OnnxOpsetImport>(), inputs,
                new[] { new OnnxValueMetadata("audio", OnnxElementType.Float, Array.Empty<OnnxDimension>()) },
                Array.Empty<string>());
        }

        public OnnxModelMetadata Metadata { get; }

        public OnnxRunnerOptions Options { get; } = new OnnxRunnerOptions();

        internal IReadOnlyDictionary<string, OnnxTensor> LastInputs { get; private set; }

        internal int Runs { get; private set; }

        internal bool Disposed { get; private set; }

        public IReadOnlyDictionary<string, OnnxTensor> Run(IReadOnlyDictionary<string, OnnxTensor> inputs)
        {
            LastInputs = inputs;
            Runs++;
            long t0 = inputs["codes_0"].Count;
            long length = t0 * samplesPerT0;
            return new Dictionary<string, OnnxTensor> { ["audio"] = OnnxTensor.FromFloats(new float[length], 1, 1, length) };
        }

        public Task<IReadOnlyDictionary<string, OnnxTensor>> RunAsync(
            IReadOnlyDictionary<string, OnnxTensor> inputs, CancellationToken cancellationToken = default) =>
            Task.FromResult(Run(inputs));

        public void Dispose() => Disposed = true;

        public ValueTask DisposeAsync()
        {
            Disposed = true;
            return ValueTask.CompletedTask;
        }
    }
}
