using System;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using CodeBrix.Ollama.ModelManager;
using SilverAssertions;
using Xunit;

namespace SpeechModelTester.ModelManagement.Tests;

/// <summary>
/// The one-time setup: refused while it is pending, skipped when its work is already in the store, and
/// run - with the temporary directory on the store's volume - when it is not.
/// </summary>
public class ModelPreparerTests
{
    /// <summary>A setup not written yet is pending, and says so in the words the application prints.</summary>
    [Theory]
    [InlineData("maya1")]
    [InlineData("qwen3-tts-voicedesign")]
    [InlineData("voxcpm2")]
    public async Task PrepareAsync_reports_a_pending_setup_as_not_implemented(string modelName)
    {
        //Arrange
        using var folder = new TempDirectory();
        SpeechModelDefinition model = SpeechModelCatalog.Find(modelName);
        var store = new FakeBundleStore(folder.Path);
        AcquiredModel acquired = await AcquireAsync(store, model);
        var preparer = new ModelPreparer(store, new ModelSetupRegistry(new IModelSetup[] { new PendingModelSetup(modelName) }));

        //Act
        Func<Task> act = () => preparer.PrepareAsync(acquired, null, TestContext.Current.CancellationToken);

        //Assert
        ModelManagementException thrown = (await act.Should().ThrowAsync<ModelManagementException>()).Which;
        thrown.Failure.Should().Be(ModelManagementFailure.SetupNotImplemented);
        thrown.Message.Should().Be("setup for " + modelName + " is not implemented yet");
        Directory.Exists(Path.Combine(folder.Path, ModelPreparer.ScratchFolderName)).Should().BeFalse();
    }

    /// <summary>
    /// Maya1's setup is the real one, and writes the speech model converted to GGUF and the SNAC decoder
    /// exported to ONNX, each named by the commit it came from.
    /// </summary>
    [Fact]
    public void CreateDefault_plans_maya1s_gguf_conversion_and_snac_export()
    {
        //Act
        IModelSetup setup = ModelSetupRegistry.CreateDefault().Find("maya1");
        var outputs = setup.PlanOutputs(SpeechModelCatalog.Maya1);

        //Assert
        setup.Should().BeOfType<DerivedModelSetup>();
        outputs.Should().HaveCount(2);
        outputs[0].StoreName.Should().Be("hf.co/maya-research/maya1:b1b9b38ca9decbfcfd6c98ea93dd502bfd0f9572-gguf");
        outputs[1].StoreName.Should().Be("hf.co/hubertsiuzdak/snac_24khz:d73ad176a12188fcf4f360ba3bf2c2fbbe8f58ec-onnx");
        outputs[0].Description.Should().Be("Maya1 converted to GGUF");
        outputs[1].Description.Should().Be("the SNAC 24 kHz decoder exported to ONNX");
        outputs[0].Role.Should().Be(ComponentRoles.SpeechModelGguf);
        outputs[0].StoreName.Should().Be(DerivedModelNames.Gguf(SpeechModelCatalog.Maya1SpeechModel));
        outputs[0].SourceStoreName.Should().Be(SpeechModelCatalog.Maya1SpeechModel.StoreName);
        outputs[1].Role.Should().Be(ComponentRoles.AudioCodecOnnx);
        outputs[1].StoreName.Should().Be(DerivedModelNames.Onnx(SpeechModelCatalog.Snac24Khz));
        outputs[1].SourceStoreName.Should().Be(SpeechModelCatalog.Snac24Khz.StoreName);
    }

    /// <summary>
    /// Qwen3-TTS's setup is the real one: ONE conversion of the pinned checkpoint, stored under the commit's name
    /// with "-gguf" - one model holding the talker and the projector.
    /// </summary>
    [Fact]
    public void CreateDefault_plans_qwen3_ttss_gguf_conversion()
    {
        //Act
        IModelSetup setup = ModelSetupRegistry.CreateDefault().Find("qwen3-tts-voicedesign");
        var outputs = setup.PlanOutputs(SpeechModelCatalog.Qwen3TtsVoiceDesign);

        //Assert
        setup.Should().BeOfType<DerivedModelSetup>().Which.Steps.Should().ContainSingle()
            .Which.Should().BeOfType<GgufConversionStep>();
        outputs.Should().HaveCount(1);
        outputs[0].StoreName.Should().Be(
            "hf.co/Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign:5ecdb67327fd37bb2e042aab12ff7391903235d3-gguf");
        outputs[0].StoreName.Should().Be(DerivedModelNames.Gguf(SpeechModelCatalog.Qwen3TtsVoiceDesignSpeechModel));
        outputs[0].SourceStoreName.Should().Be(SpeechModelCatalog.Qwen3TtsVoiceDesignSpeechModel.StoreName);
        outputs[0].Role.Should().Be(ComponentRoles.SpeechModelGguf);
        outputs[0].Description.Should().Be("Qwen3-TTS 1.7B VoiceDesign converted to GGUF (talker and projector)");
    }

    /// <summary>
    /// VoxCPM2's setup is the real one: ONE export of the pinned checkpoint through the VoxCPM2 route, stored under
    /// the commit's name with "-onnx".
    /// </summary>
    [Fact]
    public void CreateDefault_plans_voxcpm2s_onnx_export()
    {
        //Act
        IModelSetup setup = ModelSetupRegistry.CreateDefault().Find("voxcpm2");
        var outputs = setup.PlanOutputs(SpeechModelCatalog.VoxCpm2);

        //Assert
        setup.Should().BeOfType<DerivedModelSetup>().Which.Steps.Should().ContainSingle()
            .Which.Should().BeOfType<OnnxExportStep>().Which.Route.Should().Be(ExportRoute.VoxCpm2);
        outputs.Should().HaveCount(1);
        outputs[0].StoreName.Should().Be("hf.co/openbmb/VoxCPM2:7936080b41163874f38610f46f438e2c0757f9fd-onnx");
        outputs[0].StoreName.Should().Be(DerivedModelNames.Onnx(SpeechModelCatalog.VoxCpm2SpeechModel));
        outputs[0].SourceStoreName.Should().Be(SpeechModelCatalog.VoxCpm2SpeechModel.StoreName);
        outputs[0].Role.Should().Be(ComponentRoles.SpeechModelOnnx);
        outputs[0].Description.Should().Be("VoxCPM2 exported to ONNX (int8)");
    }

    /// <summary>
    /// The shipped Qwen3-TTS and VoxCPM2 setups are skipped when their output is there, without a store to convert
    /// with - which is what a store that already holds them sees - and the runner is handed the original and the
    /// derived model; for Qwen3-TTS, its projector too.
    /// </summary>
    [Fact]
    public async Task PrepareAsync_skips_the_shipped_qwen3_tts_and_voxcpm2_setups_when_their_outputs_are_there()
    {
        //Arrange
        using var folder = new TempDirectory();
        var store = new FakeBundleStore(folder.Path);
        AcquiredModel qwen = await AcquireAsync(store, SpeechModelCatalog.Qwen3TtsVoiceDesign);
        AcquiredModel vox = await AcquireAsync(store, SpeechModelCatalog.VoxCpm2);
        store.AddPresentGguf(
            DerivedModelNames.Gguf(SpeechModelCatalog.Qwen3TtsVoiceDesignSpeechModel), "/fake/talker", "/fake/projector");
        store.AddPresent(DerivedModelNames.Onnx(SpeechModelCatalog.VoxCpm2SpeechModel));
        var preparer = new ModelPreparer(store, ModelSetupRegistry.CreateDefault());
        var progress = new RecordingProgress<SetupProgress>();

        //Act
        PreparedModel preparedQwen = await preparer.PrepareAsync(qwen, progress, TestContext.Current.CancellationToken);
        PreparedModel preparedVox = await preparer.PrepareAsync(vox, null, TestContext.Current.CancellationToken);

        //Assert
        preparedQwen.Outcome.Should().Be(SetupOutcome.AlreadyDone);
        preparedQwen.Components.Should().HaveCount(2);
        PreparedComponent gguf = preparedQwen.FindComponent(ComponentRoles.SpeechModelGguf);
        gguf.ModelPath.Should().Be("/fake/talker");
        gguf.ProjectorPaths.Should().Equal("/fake/projector");
        preparedQwen.FindComponent(ComponentRoles.SpeechModel).ProjectorPaths.Should().BeEmpty();
        progress.Reports.Select(report => report.ToString()).Should()
            .Contain("setup for qwen3-tts-voicedesign: already done: every derived model is in the store");

        preparedVox.Outcome.Should().Be(SetupOutcome.AlreadyDone);
        preparedVox.Components.Should().HaveCount(2);
        preparedVox.FindComponent(ComponentRoles.SpeechModelOnnx).Files.Should().HaveCount(2);
    }

    /// <summary>The registry has a setup for every model in the catalogue, and for nothing else.</summary>
    [Fact]
    public void CreateDefault_has_a_setup_for_every_model_in_the_catalogue() =>
        ModelSetupRegistry.CreateDefault().ModelNames.OrderBy(name => name)
            .Should().Equal(SpeechModelCatalog.Names.OrderBy(name => name));

    /// <summary>When every planned output is in the store, the setup does not run: the second run costs nothing.</summary>
    [Fact]
    public async Task PrepareAsync_skips_the_setup_when_every_output_is_already_there()
    {
        //Arrange
        using var folder = new TempDirectory();
        var store = new FakeBundleStore(folder.Path);
        AcquiredModel acquired = await AcquireAsync(store, SpeechModelCatalog.Maya1);
        var outputs = Maya1Outputs();
        store.AddPresent(outputs[0].StoreName);
        store.AddPresent(outputs[1].StoreName);
        var setup = new FakeModelSetup("maya1", outputs, null);
        var preparer = new ModelPreparer(store, new ModelSetupRegistry(new[] { setup }));
        var progress = new RecordingProgress<SetupProgress>();

        //Act
        PreparedModel prepared = await preparer.PrepareAsync(acquired, progress, TestContext.Current.CancellationToken);

        //Assert
        setup.Runs.Should().Be(0);
        prepared.Outcome.Should().Be(SetupOutcome.AlreadyDone);
        prepared.Components.Select(component => component.Role).Should().Equal(
            ComponentRoles.SpeechModel,
            ComponentRoles.AudioCodec,
            ComponentRoles.SpeechModelGguf,
            ComponentRoles.AudioCodecOnnx);
        prepared.FindComponent(ComponentRoles.SpeechModelGguf).IsDerived.Should().BeTrue();
        prepared.FindComponent(ComponentRoles.SpeechModel).IsDerived.Should().BeFalse();
        progress.Reports.Single().Status.Should().Contain("already done");
    }

    /// <summary>
    /// The shipped Maya1 setup is skipped when its outputs are there, without a store to convert with: the
    /// skip is the preparer's, and nothing is converted or exported.
    /// </summary>
    [Fact]
    public async Task PrepareAsync_skips_the_shipped_maya1_setup_when_its_outputs_are_there()
    {
        //Arrange
        using var folder = new TempDirectory();
        var store = new FakeBundleStore(folder.Path);
        AcquiredModel acquired = await AcquireAsync(store, SpeechModelCatalog.Maya1);
        foreach (DerivedModel output in Maya1Outputs())
        {
            store.AddPresent(output.StoreName);
        }
        var preparer = new ModelPreparer(store, ModelSetupRegistry.CreateDefault());

        //Act
        PreparedModel prepared = await preparer.PrepareAsync(acquired, null, TestContext.Current.CancellationToken);

        //Assert
        prepared.Outcome.Should().Be(SetupOutcome.AlreadyDone);
        prepared.Components.Should().HaveCount(4);
    }

    /// <summary>
    /// A setup whose outputs are not there runs once, with the store, a scratch folder inside the store and
    /// the temporary directory pointed at it - and afterwards the scratch folder is gone and the temporary
    /// directory is what it was.
    /// </summary>
    [Fact]
    public async Task PrepareAsync_runs_the_setup_with_the_temporary_directory_in_the_store()
    {
        //Arrange
        using var folder = new TempDirectory();
        string tempBefore = Path.GetTempPath();
        var store = new FakeBundleStore(folder.Path);
        AcquiredModel acquired = await AcquireAsync(store, SpeechModelCatalog.Maya1);
        var outputs = Maya1Outputs();
        var setup = new FakeModelSetup("maya1", outputs, context =>
        {
            foreach (DerivedModel output in context.Outputs)
            {
                store.AddPresent(output.StoreName);
            }
            context.Report("converting", "writing gguf");
            return Task.CompletedTask;
        });
        var preparer = new ModelPreparer(store, new ModelSetupRegistry(new[] { setup }));
        var progress = new RecordingProgress<SetupProgress>();

        //Act
        PreparedModel prepared = await preparer.PrepareAsync(acquired, progress, TestContext.Current.CancellationToken);

        //Assert
        setup.Runs.Should().Be(1);
        prepared.Outcome.Should().Be(SetupOutcome.Ran);
        prepared.Components.Should().HaveCount(4);

        string scratch = setup.LastContext.ScratchDirectory;
        scratch.Should().StartWith(Path.Combine(folder.Path, ModelPreparer.ScratchFolderName));
        setup.ScratchExistedDuringRun.Should().BeTrue();
        Path.TrimEndingDirectorySeparator(setup.TempPathDuringRun).Should().Be(scratch);
        setup.LastContext.Acquired.Should().BeSameAs(acquired);
        setup.LastContext.FindOutput(ComponentRoles.AudioCodecOnnx).Should().BeSameAs(outputs[1]);

        Directory.Exists(scratch).Should().BeFalse();
        Directory.Exists(Path.Combine(folder.Path, ModelPreparer.ScratchFolderName)).Should().BeFalse();
        Path.GetTempPath().Should().Be(tempBefore);
        progress.Reports.Select(report => report.ToString()).Should()
            .Contain("converting: writing gguf");
    }

    /// <summary>A setup that plans nothing runs every time, which is right for one that only checks something.</summary>
    [Fact]
    public async Task PrepareAsync_runs_a_setup_that_plans_nothing_every_time()
    {
        //Arrange
        using var folder = new TempDirectory();
        var store = new FakeBundleStore(folder.Path);
        AcquiredModel acquired = await AcquireAsync(store, SpeechModelCatalog.VoxCpm2);
        var setup = new FakeModelSetup("voxcpm2", null, null);
        var preparer = new ModelPreparer(store, new ModelSetupRegistry(new[] { setup }));

        //Act
        PreparedModel first = await preparer.PrepareAsync(acquired, null, TestContext.Current.CancellationToken);
        PreparedModel second = await preparer.PrepareAsync(acquired, null, TestContext.Current.CancellationToken);

        //Assert
        setup.Runs.Should().Be(2);
        first.Outcome.Should().Be(SetupOutcome.Ran);
        second.Components.Should().HaveCount(1);
    }

    /// <summary>A setup that fails is a setup failure that keeps what it threw, and the scratch folder still goes.</summary>
    [Fact]
    public async Task PrepareAsync_reports_a_failing_setup_as_a_setup_failure()
    {
        //Arrange
        using var folder = new TempDirectory();
        var store = new FakeBundleStore(folder.Path);
        AcquiredModel acquired = await AcquireAsync(store, SpeechModelCatalog.VoxCpm2);
        var failure = new NotSupportedException("this architecture is not converted");
        var setup = new FakeModelSetup("voxcpm2", null, _ => Task.FromException(failure));
        var preparer = new ModelPreparer(store, new ModelSetupRegistry(new[] { setup }));

        //Act
        Func<Task> act = () => preparer.PrepareAsync(acquired, null, TestContext.Current.CancellationToken);

        //Assert
        ModelManagementException thrown = (await act.Should().ThrowAsync<ModelManagementException>()).Which;
        thrown.Failure.Should().Be(ModelManagementFailure.SetupFailed);
        thrown.InnerException.Should().BeSameAs(failure);
        thrown.Message.Should().Contain("this architecture is not converted");
        Directory.Exists(Path.Combine(folder.Path, ModelPreparer.ScratchFolderName)).Should().BeFalse();
    }

    /// <summary>A setup that finishes without writing what it planned has not done its work.</summary>
    [Fact]
    public async Task PrepareAsync_fails_when_a_planned_output_is_still_missing()
    {
        //Arrange
        using var folder = new TempDirectory();
        var store = new FakeBundleStore(folder.Path);
        AcquiredModel acquired = await AcquireAsync(store, SpeechModelCatalog.Maya1);
        var setup = new FakeModelSetup("maya1", Maya1Outputs(), null);
        var preparer = new ModelPreparer(store, new ModelSetupRegistry(new[] { setup }));

        //Act
        Func<Task> act = () => preparer.PrepareAsync(acquired, null, TestContext.Current.CancellationToken);

        //Assert
        ModelManagementException thrown = (await act.Should().ThrowAsync<ModelManagementException>()).Which;
        thrown.Failure.Should().Be(ModelManagementFailure.SetupFailed);
        thrown.Message.Should().Contain("-gguf is not in the store");
    }

    /// <summary>A model with no setup registered is a setup that has not been written.</summary>
    [Fact]
    public async Task PrepareAsync_reports_a_model_without_a_setup_as_not_implemented()
    {
        //Arrange
        using var folder = new TempDirectory();
        var store = new FakeBundleStore(folder.Path);
        AcquiredModel acquired = await AcquireAsync(store, SpeechModelCatalog.VoxCpm2);
        var preparer = new ModelPreparer(store, new ModelSetupRegistry(Array.Empty<IModelSetup>()));

        //Act
        Func<Task> act = () => preparer.PrepareAsync(acquired, null, TestContext.Current.CancellationToken);

        //Assert
        (await act.Should().ThrowAsync<ModelManagementException>())
            .Which.Failure.Should().Be(ModelManagementFailure.SetupNotImplemented);
    }

    /// <summary>The temporary directory goes back to exactly what it was, "not set" included.</summary>
    [Fact]
    public void TemporaryDirectoryScope_restores_the_previous_values()
    {
        //Arrange
        using var folder = new TempDirectory();
        string variable = TemporaryDirectoryScope.Variables[0];
        string before = Environment.GetEnvironmentVariable(variable);

        //Act
        string during;
        using (TemporaryDirectoryScope.RedirectTo(folder.Path))
        {
            during = Environment.GetEnvironmentVariable(variable);
        }

        //Assert
        during.Should().Be(Path.GetFullPath(folder.Path));
        Environment.GetEnvironmentVariable(variable).Should().Be(before);
    }

    /// <summary>A folder that does not exist cannot be the temporary directory.</summary>
    [Fact]
    public void TemporaryDirectoryScope_refuses_a_folder_that_does_not_exist()
    {
        //Arrange
        using var folder = new TempDirectory();

        //Act
        Action act = () => TemporaryDirectoryScope.RedirectTo(folder.Combine("missing"));

        //Assert
        act.Should().Throw<DirectoryNotFoundException>();
    }

    /// <summary>
    /// What the shipped Maya1 setup plans.
    /// </summary>
    /// <returns>The GGUF conversion, then the SNAC export.</returns>
    private static System.Collections.Generic.IReadOnlyList<DerivedModel> Maya1Outputs()
    {
        return ModelSetupRegistry.CreateDefault().Find("maya1").PlanOutputs(SpeechModelCatalog.Maya1);
    }

    /// <summary>
    /// A model whose every repository is in a fake store, acquired.
    /// </summary>
    /// <param name="store">The fake store.</param>
    /// <param name="model">The model.</param>
    /// <returns>The acquired model.</returns>
    private static async Task<AcquiredModel> AcquireAsync(FakeBundleStore store, SpeechModelDefinition model)
    {
        foreach (PinnedRepository repository in model.Repositories)
        {
            store.AddPresent(repository);
        }

        return await new ModelAcquirer(store)
            .AcquireAsync(model, false, null, TestContext.Current.CancellationToken);
    }
}
