using System;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using SilverAssertions;
using Xunit;

namespace CodeBrix.Ollama.ModelRunner.Tests;

/// <summary>
/// VoxCPM2's generation loop on a scripted network: the stop head obeyed only from the minimum on and its patch
/// kept, ties not stopping, the limit and the cache ending a run, the bad-case retries with the next seed, and the
/// noise drawn from the seed.
/// </summary>
public sealed class VoxCpm2GeneratorTests
{
    private const int Patch = 256;
    private static readonly long[] Ids = { 5, 6, 7, 101 };

    /// <summary>A stop at step 5 ends the audio with that patch kept, without feeding it back.</summary>
    [Fact]
    public async Task The_stop_head_ends_the_audio_and_its_patch_is_kept()
    {
        //Arrange
        ScriptedNetwork network = new ScriptedNetwork(Patch, new[] { 5 });

        //Act
        VoxCpm2Generation generation = await Generator(network).GenerateAsync(Ids, Limits(100, 4), 7, CancellationToken.None);

        //Assert
        generation.FinishReason.Should().Be(FinishReason.Stop);
        generation.Patches.Should().HaveCount(6);
        generation.Attempts.Should().Be(1);
        generation.GeneratedPatches.Should().Be(6);
        network.Advances.Should().Be(5);
        network.Prefills.Should().Be(1);
        network.PrefillIds.Should().Equal(Ids);
        network.Estimates.Should().Be(6 * 9);
    }

    /// <summary>
    /// A stop before the minimum is ignored: with VoxCPM's min_len = 2 (four patches) a stop head that says stop
    /// from the first step ends the audio at the fourth patch, i = 3, the first i above min_len.
    /// </summary>
    [Fact]
    public async Task A_stop_before_the_minimum_is_ignored()
    {
        //Arrange
        ScriptedNetwork network = new ScriptedNetwork(Patch, new[] { 0 });

        //Act
        VoxCpm2Generation generation = await Generator(network).GenerateAsync(Ids, Limits(100, 4), 7, CancellationToken.None);

        //Assert
        generation.FinishReason.Should().Be(FinishReason.Stop);
        generation.Patches.Should().HaveCount(4);
        network.Advances.Should().Be(3);
    }

    /// <summary>A minimum of nought lets the very first patch be the last.</summary>
    [Fact]
    public async Task A_minimum_of_nought_lets_the_first_patch_end_the_audio()
    {
        //Arrange
        ScriptedNetwork network = new ScriptedNetwork(Patch, new[] { 0 });

        //Act
        VoxCpm2Generation generation = await Generator(network).GenerateAsync(Ids, Limits(100, 0), 7, CancellationToken.None);

        //Assert
        generation.Patches.Should().HaveCount(1);
        network.Advances.Should().Be(0);
    }

    /// <summary>A run that never stops ends at the limit, with the limit's reason, and the last patch is not fed back.</summary>
    [Theory]
    [InlineData(FinishReason.Length)]
    [InlineData(FinishReason.ContextFull)]
    public async Task A_run_that_never_stops_ends_at_the_limit_with_its_reason(FinishReason atLimit)
    {
        //Arrange
        ScriptedNetwork network = new ScriptedNetwork(Patch, new[] { -1 });
        VoxCpm2Limits limits = new VoxCpm2Limits(12, 4, atLimit, 1000);

        //Act
        VoxCpm2Generation generation = await Generator(network).GenerateAsync(Ids, limits, 7, CancellationToken.None);

        //Assert
        generation.FinishReason.Should().Be(atLimit);
        generation.Patches.Should().HaveCount(12);
        network.Advances.Should().Be(11);
    }

    /// <summary>Equal stop logits are not a stop: torch's argmax takes the first of a tie.</summary>
    [Fact]
    public async Task A_tie_in_the_stop_logits_is_not_a_stop()
    {
        //Arrange
        TieNetwork network = new TieNetwork(Patch);

        //Act
        VoxCpm2Generation generation = await Generator(network).GenerateAsync(Ids, Limits(9, 4), 7, CancellationToken.None);

        //Assert
        generation.FinishReason.Should().Be(FinishReason.Length);
        generation.Patches.Should().HaveCount(9);
    }

    /// <summary>
    /// Three runs that never stop are three attempts - seed, seed + 1, seed + 2 - from one prompt, and the third is
    /// kept; every attempt's patches are counted.
    /// </summary>
    [Fact]
    public async Task A_run_away_is_retried_twice_with_the_next_seeds_and_the_third_is_kept()
    {
        //Arrange
        ScriptedNetwork network = new ScriptedNetwork(Patch, new[] { -1 });
        VoxCpm2Limits limits = new VoxCpm2Limits(20, 4, FinishReason.Length, 18);

        //Act
        VoxCpm2Generation generation = await Generator(network).GenerateAsync(Ids, limits, 1234, CancellationToken.None);

        //Assert
        generation.Attempts.Should().Be(3);
        generation.GeneratedPatches.Should().Be(60);
        generation.Patches.Should().HaveCount(20);
        generation.FinishReason.Should().Be(FinishReason.Length);
        network.Prefills.Should().Be(1);
        generation.Patches[0].Should().Equal(Noise(1236, 1)[0]);
    }

    /// <summary>A bad first attempt and a good second: the second is kept, and only one retry is made.</summary>
    [Fact]
    public async Task A_good_second_attempt_is_kept()
    {
        //Arrange
        ScriptedNetwork network = new ScriptedNetwork(Patch, new[] { -1, 6 });
        VoxCpm2Limits limits = new VoxCpm2Limits(20, 4, FinishReason.Length, 18);

        //Act
        VoxCpm2Generation generation = await Generator(network).GenerateAsync(Ids, limits, 1234, CancellationToken.None);

        //Assert
        generation.Attempts.Should().Be(2);
        generation.FinishReason.Should().Be(FinishReason.Stop);
        generation.Patches.Should().HaveCount(7);
        generation.GeneratedPatches.Should().Be(27);
        generation.Patches[0].Should().Equal(Noise(1235, 1)[0]);
    }

    /// <summary>A run that stopped, but only at L * 6.0 patches or later, is a bad case too.</summary>
    [Fact]
    public async Task A_late_stop_is_a_bad_case_too()
    {
        //Arrange: the threshold is 18 patches; the first attempt stops at the 19th, the second at the 7th.
        ScriptedNetwork network = new ScriptedNetwork(Patch, new[] { 18, 6 });
        VoxCpm2Limits limits = new VoxCpm2Limits(30, 4, FinishReason.Length, 18);

        //Act
        VoxCpm2Generation generation = await Generator(network).GenerateAsync(Ids, limits, 1, CancellationToken.None);

        //Assert
        generation.Attempts.Should().Be(2);
        generation.Patches.Should().HaveCount(7);
    }

    /// <summary>With retries off, or one attempt allowed, a run-away is kept as it is.</summary>
    [Theory]
    [InlineData(false, 3)]
    [InlineData(true, 1)]
    public async Task Without_retries_a_run_away_is_kept(bool retry, int maxAttempts)
    {
        //Arrange
        ScriptedNetwork network = new ScriptedNetwork(Patch, new[] { -1 });
        VoxCpm2Limits limits = new VoxCpm2Limits(20, 4, FinishReason.Length, 18);

        //Act
        VoxCpm2Generation generation = await Generator(network, retry, maxAttempts)
            .GenerateAsync(Ids, limits, 1234, CancellationToken.None);

        //Assert
        generation.Attempts.Should().Be(1);
        generation.GeneratedPatches.Should().Be(20);
    }

    /// <summary>
    /// With a zero velocity every patch IS its noise: 256 standard normal draws from SpeechNoise(seed), in order, a
    /// patch after another; the same seed gives the same patches, another seed others.
    /// </summary>
    [Fact]
    public async Task The_noise_is_drawn_from_the_seed_patch_after_patch()
    {
        //Arrange
        ScriptedNetwork first = new ScriptedNetwork(Patch, new[] { 4 });
        ScriptedNetwork second = new ScriptedNetwork(Patch, new[] { 4 });
        ScriptedNetwork other = new ScriptedNetwork(Patch, new[] { 4 });

        //Act
        VoxCpm2Generation a = await Generator(first).GenerateAsync(Ids, Limits(100, 4), 99, CancellationToken.None);
        VoxCpm2Generation b = await Generator(second).GenerateAsync(Ids, Limits(100, 4), 99, CancellationToken.None);
        VoxCpm2Generation c = await Generator(other).GenerateAsync(Ids, Limits(100, 4), 100, CancellationToken.None);

        //Assert
        float[][] expected = Noise(99, 5);
        for (int i = 0; i < 5; i++)
        {
            a.Patches[i].Should().Equal(expected[i]);
            b.Patches[i].Should().Equal(a.Patches[i]);
        }

        c.Patches[0].Should().NotEqual(a.Patches[0]);
    }

    /// <summary>The previous patch conditions the next one; the first is conditioned on noughts.</summary>
    [Fact]
    public async Task The_previous_patch_conditions_the_next()
    {
        //Arrange
        ScriptedNetwork network = new ScriptedNetwork(Patch, new[] { 3 });

        //Act
        VoxCpm2Generation generation = await Generator(network).GenerateAsync(Ids, Limits(100, 4), 3, CancellationToken.None);

        //Assert
        network.Conditions.Take(9).Should().OnlyContain(c => c.All(v => v == 0f));
        network.Conditions.Skip(9).Take(9).Should().OnlyContain(c => c.SequenceEqual(generation.Patches[0]));
        network.AdvancedPatches[0].Should().Equal(generation.Patches[0]);
    }

    /// <summary>A cancelled token stops the loop.</summary>
    [Fact]
    public async Task Cancellation_stops_the_loop()
    {
        //Arrange
        ScriptedNetwork network = new ScriptedNetwork(Patch, new[] { -1 });
        using CancellationTokenSource source = new CancellationTokenSource();
        source.Cancel();

        //Act
        Func<Task> act = () => Generator(network).GenerateAsync(Ids, Limits(100, 4), 3, source.Token);

        //Assert
        await act.Should().ThrowAsync<OperationCanceledException>();
    }

    private static VoxCpm2Generator Generator(IVoxCpm2Network network, bool retry = true, int maxAttempts = 3) =>
        new VoxCpm2Generator(network, new VoxCpm2FlowSampler(10, 2f, 1.0, true, 1e-8, 0.04), 1f, retry, maxAttempts);

    private static VoxCpm2Limits Limits(int maxPatches, int minPatches) =>
        new VoxCpm2Limits(maxPatches, minPatches, FinishReason.Length, 10_000);

    private static float[][] Noise(uint seed, int patches)
    {
        SpeechNoise noise = new SpeechNoise(seed);
        float[][] result = new float[patches][];
        for (int i = 0; i < patches; i++)
        {
            result[i] = new float[Patch];
            noise.Fill(result[i]);
        }

        return result;
    }

    /// <summary>A network whose stop logits are always a tie.</summary>
    private sealed class TieNetwork : IVoxCpm2Network
    {
        internal TieNetwork(int patchValues) => PatchValues = patchValues;

        public int PatchValues { get; }

        public Task<VoxCpm2LmState> PrefillAsync(long[] ids, CancellationToken cancellationToken) =>
            Task.FromResult(new VoxCpm2LmState(new float[1], new float[1], ids.Length, null));

        public Task<(float[] Mu, float[] StopLogits)> HeadsAsync(VoxCpm2LmState state, CancellationToken cancellationToken) =>
            Task.FromResult((new float[1], new[] { 0.25f, 0.25f }));

        public Task<float[]> EstimateAsync(float[] x, float[] mu, float t, float[] previous, CancellationToken cancellationToken) =>
            Task.FromResult(new float[2 * PatchValues]);

        public Task<VoxCpm2LmState> AdvanceAsync(VoxCpm2LmState state, float[] patch, CancellationToken cancellationToken) =>
            Task.FromResult(new VoxCpm2LmState(state.LmHidden, state.ResidualHidden, state.Positions + 1, null));
    }
}
