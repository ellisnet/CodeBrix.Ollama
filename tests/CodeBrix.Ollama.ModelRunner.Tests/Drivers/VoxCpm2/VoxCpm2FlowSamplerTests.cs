using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using SilverAssertions;
using Xunit;

namespace CodeBrix.Ollama.ModelRunner.Tests;

/// <summary>
/// VoxCPM2's flow-matching sampler: the sway schedule and its step sizes as the graph contract lists them, the
/// zeroed first steps of CFG-Zero*, the guidance formula against hand-computed values, and the Euler solve.
/// </summary>
public sealed class VoxCpm2FlowSamplerTests
{
    /// <summary>The contract's float32 schedule for ten steps.</summary>
    private static readonly float[] TenSteps =
    {
        1.0f, 0.956434f, 0.909017f, 0.853990f, 0.787785f, 0.707107f, 0.609017f, 0.491007f, 0.351057f, 0.187688f, 0.0f,
    };

    /// <summary>The contract's step sizes for the nine estimator calls.</summary>
    private static readonly float[] StepSizes =
    {
        0.047418f, 0.055026f, 0.066205f, 0.080678f, 0.098090f, 0.118010f, 0.139950f, 0.163368f, 0.187688f,
    };

    /// <summary>Ten steps with sway 1.0 give the contract's schedule, from exactly 1 to exactly 0.</summary>
    [Fact]
    public void SwaySchedule_for_ten_steps_is_the_contracts()
    {
        //Arrange and act
        float[] schedule = VoxCpm2FlowSampler.SwaySchedule(10, 1.0);

        //Assert
        schedule.Should().HaveCount(11);
        schedule[0].Should().Be(1f);
        schedule[10].Should().Be(0f);
        for (int k = 0; k < schedule.Length; k++) schedule[k].Should().BeApproximately(TenSteps[k], 1e-6f);
        for (int k = 1; k < 10; k++) (schedule[k] - schedule[k + 1]).Should().BeApproximately(StepSizes[k - 1], 2e-6f);
    }

    /// <summary>Sway 0 is the plain linear schedule; any sway keeps the endpoints.</summary>
    [Fact]
    public void SwaySchedule_without_sway_is_linear()
    {
        //Arrange and act
        float[] linear = VoxCpm2FlowSampler.SwaySchedule(4, 0.0);

        //Assert
        linear.Should().Equal(1f, 0.75f, 0.5f, 0.25f, 0f);
    }

    /// <summary>CFG-Zero* zeroes max(1, int((n + 1) * 0.04)) steps: one up to 48 steps, two from 49.</summary>
    [Theory]
    [InlineData(1, 1)]
    [InlineData(10, 1)]
    [InlineData(48, 1)]
    [InlineData(49, 2)]
    [InlineData(100, 4)]
    public void ZeroInitStepCount_is_max_one_and_four_percent_of_the_points(int timesteps, int expected)
    {
        //Arrange, act and assert
        VoxCpm2FlowSampler.ZeroInitStepCount(timesteps, 0.04).Should().Be(expected);
    }

    /// <summary>
    /// vc = [1, 2], vu = [3, 4]: s* = 11 / 25 = 0.44, so v = vu * 0.44 + 2 * (vc - vu * 0.44) = [0.68, 2.24].
    /// </summary>
    [Fact]
    public void Guide_with_cfg_zero_star_matches_the_hand_computed_values()
    {
        //Arrange
        float[] velocity = new float[2];

        //Act
        VoxCpm2FlowSampler.Guide(new[] { 1f, 2f }, new[] { 3f, 4f }, 2f, true, 1e-8, velocity);

        //Assert
        velocity[0].Should().BeApproximately(0.68f, 1e-6f);
        velocity[1].Should().BeApproximately(2.24f, 1e-6f);
    }

    /// <summary>Without CFG-Zero* the scale is 1: v = vu + cfg * (vc - vu) = [-1, 0].</summary>
    [Fact]
    public void Guide_without_cfg_zero_star_is_plain_guidance()
    {
        //Arrange
        float[] velocity = new float[2];

        //Act
        VoxCpm2FlowSampler.Guide(new[] { 1f, 2f }, new[] { 3f, 4f }, 2f, false, 1e-8, velocity);

        //Assert
        velocity.Should().Equal(-1f, 0f);
    }

    /// <summary>A zero unconditional velocity makes s* = 0 / 1e-8 = 0, so the result is cfg times the conditional one.</summary>
    [Fact]
    public void Guide_with_a_zero_unconditional_velocity_scales_the_conditional_one()
    {
        //Arrange
        float[] velocity = new float[3];

        //Act
        VoxCpm2FlowSampler.Guide(new[] { 0.5f, -1f, 2f }, new float[3], 2f, true, 1e-8, velocity);

        //Assert
        velocity.Should().Equal(1f, -2f, 4f);
    }

    /// <summary>
    /// s* is taken over the WHOLE patch: vc = [1, 0], vu = [1, 1] gives s* = 1 / 2 (with epsilon 1e-8), so
    /// v = [0.5, 0.5] + 2 * ([0.5, -0.5]) = [1.5, -0.5].
    /// </summary>
    [Fact]
    public void Guide_takes_the_optimized_scale_over_the_whole_patch()
    {
        //Arrange
        float[] velocity = new float[2];

        //Act
        VoxCpm2FlowSampler.Guide(new[] { 1f, 0f }, new[] { 1f, 1f }, 2f, true, 1e-8, velocity);

        //Assert
        velocity[0].Should().BeApproximately(1.5f, 1e-6f);
        velocity[1].Should().BeApproximately(-0.5f, 1e-6f);
    }

    /// <summary>
    /// Ten steps run the estimator nine times, at t_span[1..9], and with a constant guided velocity the patch moves
    /// by that velocity times t_span[1] - 0 - the first step's zero velocity leaves it where it was.
    /// </summary>
    [Fact]
    public async Task SolveAsync_skips_the_first_step_and_steps_down_the_schedule()
    {
        //Arrange
        VoxCpm2FlowSampler sampler = new VoxCpm2FlowSampler(10, 2f, 1.0, true, 1e-8, 0.04);
        float[] x = { 1f, -1f };
        List<float> times = new List<float>();

        // vc = vu = [1, 1]: s* = 2 / (2 + 1e-8), so v is (almost exactly) [1, 1].
        Task<float[]> Estimate(float[] current, float t, CancellationToken token)
        {
            times.Add(t);
            return Task.FromResult(new[] { 1f, 1f, 1f, 1f });
        }

        //Act
        await sampler.SolveAsync(x, Estimate, CancellationToken.None);

        //Assert
        sampler.EstimatorCalls.Should().Be(9);
        times.Should().HaveCount(9);
        for (int k = 0; k < 9; k++) times[k].Should().BeApproximately(TenSteps[k + 1], 2e-6f);
        x[0].Should().BeApproximately(1f - TenSteps[1], 1e-5f);
        x[1].Should().BeApproximately(-1f - TenSteps[1], 1e-5f);
    }

    /// <summary>Without CFG-Zero* every step runs the estimator.</summary>
    [Fact]
    public async Task SolveAsync_without_cfg_zero_star_runs_every_step()
    {
        //Arrange
        VoxCpm2FlowSampler sampler = new VoxCpm2FlowSampler(10, 2f, 1.0, false, 1e-8, 0.04);
        int calls = 0;

        //Act
        await sampler.SolveAsync(new float[4], (_, _, _) =>
        {
            calls++;
            return Task.FromResult(new float[8]);
        }, CancellationToken.None);

        //Assert
        calls.Should().Be(10);
        sampler.EstimatorCalls.Should().Be(10);
    }

    /// <summary>An estimator that writes the wrong number of velocities is an inference failure.</summary>
    [Fact]
    public async Task SolveAsync_refuses_a_batch_of_the_wrong_size()
    {
        //Arrange
        VoxCpm2FlowSampler sampler = new VoxCpm2FlowSampler(10, 2f, 1.0, true, 1e-8, 0.04);

        //Act
        Func<Task> act = () => sampler.SolveAsync(new float[4], (_, _, _) => Task.FromResult(new float[4]), CancellationToken.None);

        //Assert
        await act.Should().ThrowAsync<InferenceException>();
    }
}
