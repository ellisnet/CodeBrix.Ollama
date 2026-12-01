using System;
using System.Collections.Generic;
using System.IO;
using System.Threading;
using System.Threading.Tasks;
using CodeBrix.Ollama.ModelManager;
using CodeBrix.Ollama.ModelRunner;
using SilverAssertions;
using Xunit;

namespace CodeBrix.Ollama.EndToEnd.Tests;

/// <summary>
/// SNAC's decoder, exported by the store and run by the runner, held to a plain C# reference of the publisher's
/// modules: first on small synthetic checkpoints made up here, then on the published 24 kHz weights.
/// </summary>
/// <remarks>
/// <para>
/// THE AGREED VALIDATION PLAN for the codec Maya1 writes codes for. Three independent pieces meet here: the
/// store's managed export (weight norm folded, the graph built), the runner's managed ONNX interpreter (its
/// convolution and transposed-convolution kernels above all), and <see cref="SnacReferenceDecoder"/>, which is
/// written straight from <c>layers.py</c> in double precision and shares no code with either. The same codes and
/// the same noise go into the graph and the reference, and the largest difference anywhere in the audio is what
/// is measured.
/// </para>
/// <para>
/// The synthetic checkpoints are small enough to export and decode in a second, and they cover what the published
/// model does not: an odd upsampling stride, a model that is not depthwise, and the legacy <c>weight_g/weight_v</c>
/// naming. They need nothing downloaded, but carry the project's gate like every test here. The published weights
/// need the speech store, named by <see cref="TestGates.SpeechStoreDirectory"/>.
/// </para>
/// </remarks>
public sealed class SnacDecoderReferenceTests
{
    private readonly ITestOutputHelper _output;

    /// <summary>Takes the output the measured differences go to.</summary>
    /// <param name="output">Where each comparison reports what it measured.</param>
    public SnacDecoderReferenceTests(ITestOutputHelper output)
    {
        _output = output;
    }

    [EnvGatedFact(TestGates.RunLiveTests)]
    public Task a_depthwise_synthetic_snac_with_an_odd_stride_decodes_as_the_reference_does() =>
        CompareSyntheticAsync(new[] { 2, 3 }, new[] { 3, 2 }, true, false, 11);

    [EnvGatedFact(TestGates.RunLiveTests)]
    public Task a_full_width_synthetic_snac_with_legacy_names_decodes_as_the_reference_does() =>
        CompareSyntheticAsync(new[] { 2, 2, 2 }, new[] { 2, 2, 2 }, false, true, 12);

    [EnvPathGatedFact(TestGates.SpeechStoreDirectory, new[] { TestGates.RunLiveTests })]
    public async Task the_stores_snac_24khz_decoder_decodes_the_published_weights_as_the_reference_does()
    {
        //Arrange
        CancellationToken cancellationToken = TestContext.Current.CancellationToken;
        using ModelStore store = SpeechStore.Open();
        Dictionary<string, string> source = await SpeechStore.FilesAsync(store, SpeechStore.SnacCheckpoint, cancellationToken);
        Dictionary<string, string> exported = await SpeechStore.FilesAsync(store, SpeechStore.SnacDecoder, cancellationToken);

        string config = await File.ReadAllTextAsync(source["config.json"], cancellationToken);
        Dictionary<string, ReferenceTensor> weights = TorchStateDictionary.Read(source["pytorch_model.bin"]);
        SnacReferenceDecoder reference = new SnacReferenceDecoder(config, weights);

        await using IOnnxModel graph = await OnnxModel.LoadFromFilesAsync(
            exported, "snac_decoder.onnx", null, cancellationToken);

        //Act and assert
        double worst = await CompareAsync(graph, reference, 4096, 4, 4, 2026, "snac_24khz (published weights)");
        worst.Should().BeLessThan(1e-3);
    }

    private async Task CompareSyntheticAsync(int[] encoderRates, int[] decoderRates, bool depthwise, bool legacy, ulong seed)
    {
        //Arrange
        CancellationToken cancellationToken = TestContext.Current.CancellationToken;
        SyntheticSnacCheckpoint checkpoint = new SyntheticSnacCheckpoint(encoderRates, decoderRates, depthwise, legacy, seed);

        using TempWorkDirectory work = new TempWorkDirectory("snac-synthetic");
        checkpoint.WriteTo(work.DirectoryPath);
        string storeDirectory = work.Combine("store");
        Directory.CreateDirectory(storeDirectory);

        using ModelStore store = new ModelStore(new ModelStoreOptions { StoreDirectory = storeDirectory });
        const string sourceName = "local/test/snac-synthetic:latest";
        await store.ImportBundleAsync(sourceName, work.DirectoryPath, null, cancellationToken);

        ExportResult export = await store.ExportToOnnxAsync(
            sourceName,
            new ExportOptions { Route = ExportRoute.SnacDecoder, OutputName = "local/test/snac-synthetic:onnx" },
            null,
            cancellationToken);
        Dictionary<string, string> files = await SpeechStore.FilesAsync(store, export.Name, cancellationToken);

        await using IOnnxModel graph = await OnnxModel.LoadFromFilesAsync(files, "snac_decoder.onnx", null, cancellationToken);
        SnacReferenceDecoder reference = new SnacReferenceDecoder(checkpoint.ConfigJson, checkpoint.Tensors);

        //Act
        string label = $"synthetic depthwise={depthwise} rates=[{string.Join(",", decoderRates)}] legacy={legacy}";
        double worst = await CompareAsync(graph, reference, checkpoint.CodebookSize, 4, 16, (int)seed, label);

        //Assert
        export.RouteUsed.Should().Be(ExportRoute.SnacDecoder);
        worst.Should().BeLessThan(1e-4);
    }

    /// <summary>Runs the graph and the reference on the same random codes and noise and reports how far apart they are.</summary>
    /// <returns>The largest absolute difference in the audio.</returns>
    private async Task<double> CompareAsync(
        IOnnxModel graph, SnacReferenceDecoder reference, int codebookSize, int coarsestStride, int t0, int seed, string label)
    {
        Random random = new Random(seed);
        long[][] codes = { new long[t0], new long[2 * t0], new long[4 * t0] };
        foreach (long[] level in codes)
        {
            for (int i = 0; i < level.Length; i++) level[i] = random.Next(codebookSize);
        }

        long[] noisePerT0 = reference.NoiseLengthsPerT0();
        List<float[]> noise = new List<float[]>();
        Dictionary<string, OnnxTensor> inputs = new Dictionary<string, OnnxTensor>(StringComparer.Ordinal);
        for (int q = 0; q < codes.Length; q++)
        {
            inputs["codes_" + q] = OnnxTensor.FromInt64(codes[q], 1, codes[q].Length);
        }

        for (int k = 0; k < noisePerT0.Length; k++)
        {
            float[] values = Gaussian(random, noisePerT0[k] * t0);
            noise.Add(values);
            inputs["noise_" + k] = OnnxTensor.FromFloats(values, 1, 1, values.Length);
        }

        DateTime started = DateTime.UtcNow;
        IReadOnlyDictionary<string, OnnxTensor> outputs = await graph.RunAsync(inputs, TestContext.Current.CancellationToken);
        TimeSpan graphTime = DateTime.UtcNow - started;

        started = DateTime.UtcNow;
        float[] expected = reference.Decode(codes, noise);
        TimeSpan referenceTime = DateTime.UtcNow - started;

        float[] actual = outputs["audio"].Floats;
        actual.Should().HaveCount(expected.Length);
        (expected.Length % (coarsestStride * t0)).Should().Be(0);

        double worst = 0;
        double squares = 0;
        double energy = 0;
        int unsaturated = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            float.IsFinite(actual[i]).Should().BeTrue();
            double difference = Math.Abs((double)actual[i] - expected[i]);
            worst = Math.Max(worst, difference);
            squares += difference * difference;
            energy += (double)expected[i] * expected[i];
            if (Math.Abs(expected[i]) < 0.95) unsaturated++;
        }

        _output.WriteLine(
            $"{label}: {expected.Length} samples, max |graph - reference| = {worst:E3}, rms difference = "
            + $"{Math.Sqrt(squares / expected.Length):E3}, reference rms = {Math.Sqrt(energy / expected.Length):F4}, "
            + $"unsaturated = {100.0 * unsaturated / expected.Length:F1}%, graph {graphTime.TotalMilliseconds:F0} ms, "
            + $"reference {referenceTime.TotalMilliseconds:F0} ms");

        // A comparison of two outputs pinned at the tanh's limits would prove nothing.
        unsaturated.Should().BeGreaterThan(expected.Length / 2);
        return worst;
    }

    private static float[] Gaussian(Random random, long count)
    {
        float[] values = new float[count];
        for (long i = 0; i < count; i++)
        {
            double u1 = 1.0 - random.NextDouble();
            double u2 = random.NextDouble();
            values[i] = (float)(Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2));
        }

        return values;
    }
}
