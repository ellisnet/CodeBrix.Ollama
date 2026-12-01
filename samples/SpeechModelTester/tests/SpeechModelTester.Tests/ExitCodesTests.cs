using System;
using System.Linq;
using SilverAssertions;
using SpeechModelTester.ModelManagement;
using SpeechModelTester.ModelRunning;
using Xunit;

namespace SpeechModelTester.Tests;

/// <summary>The exit codes, in one place, and which failure ends with which.</summary>
public class ExitCodesTests
{
    /// <summary>The codes a script can rely on.</summary>
    [Fact]
    public void Codes_have_the_documented_values()
    {
        //Assert
        ExitCodes.Success.Should().Be(0);
        ExitCodes.Usage.Should().Be(1);
        ExitCodes.InvalidSettings.Should().Be(2);
        ExitCodes.ModelMissing.Should().Be(3);
        ExitCodes.NotImplemented.Should().Be(4);
        ExitCodes.DownloadFailed.Should().Be(5);
        ExitCodes.Unexpected.Should().Be(6);
        ExitCodes.Cancelled.Should().Be(130);
    }

    /// <summary>Every code is described once, in numeric order, for the help text.</summary>
    [Fact]
    public void Descriptions_cover_every_code_once_in_order()
    {
        //Assert
        ExitCodes.Descriptions.Select(entry => entry.Key).Should().Equal(0, 1, 2, 3, 4, 5, 6, 130);
        ExitCodes.Descriptions.All(entry => !string.IsNullOrWhiteSpace(entry.Value)).Should().BeTrue();
    }

    /// <summary>Each failure of the store ends with its own code; anything else is unexpected.</summary>
    [Theory]
    [InlineData(ModelManagementFailure.ModelMissing, 3)]
    [InlineData(ModelManagementFailure.DownloadFailed, 5)]
    [InlineData(ModelManagementFailure.SetupNotImplemented, 4)]
    [InlineData(ModelManagementFailure.SetupFailed, 6)]
    [InlineData(ModelManagementFailure.Unknown, 6)]
    public void Store_failures_map_to_their_codes(ModelManagementFailure failure, int expected) =>
        SpeechTestRun.ToExitCode(failure).Should().Be(expected);

    /// <summary>Each failure of the runner ends with its own code; a rejected override is the settings file's fault.</summary>
    [Theory]
    [InlineData(SpeechRunningFailure.NotImplemented, 4)]
    [InlineData(SpeechRunningFailure.InvalidSetting, 2)]
    [InlineData(SpeechRunningFailure.MissingFiles, 6)]
    [InlineData(SpeechRunningFailure.LoadFailed, 6)]
    [InlineData(SpeechRunningFailure.GenerationFailed, 6)]
    [InlineData(SpeechRunningFailure.WriteFailed, 6)]
    [InlineData(SpeechRunningFailure.Unknown, 6)]
    public void Runner_failures_map_to_their_codes(SpeechRunningFailure failure, int expected) =>
        SpeechTestRun.ToExitCode(failure).Should().Be(expected);

    /// <summary>Every kind of failure either library can raise has a mapping.</summary>
    [Fact]
    public void Every_failure_kind_has_a_code()
    {
        //Assert
        foreach (ModelManagementFailure failure in Enum.GetValues<ModelManagementFailure>())
        {
            ExitCodes.Descriptions.Any(entry => entry.Key == SpeechTestRun.ToExitCode(failure)).Should().BeTrue();
        }
        foreach (SpeechRunningFailure failure in Enum.GetValues<SpeechRunningFailure>())
        {
            ExitCodes.Descriptions.Any(entry => entry.Key == SpeechTestRun.ToExitCode(failure)).Should().BeTrue();
        }
    }

    /// <summary>A chosen seed is never the one the native engine reserves.</summary>
    [Fact]
    public void ChooseRandomSeed_never_answers_the_reserved_seed()
    {
        //Assert
        for (int attempt = 0; attempt < 1000; attempt++)
        {
            SpeechTesterServices.ChooseRandomSeed().Should().BeLessThan(SpeechRequest.ReservedSeed);
        }
    }
}
