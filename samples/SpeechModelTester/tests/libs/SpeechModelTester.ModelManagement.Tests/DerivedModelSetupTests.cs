using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using CodeBrix.Ollama.ModelManager;
using SilverAssertions;
using Xunit;

namespace SpeechModelTester.ModelManagement.Tests;

/// <summary>
/// The real one-time setups, run by the real preparer against a fake store: Maya1's GGUF conversion and
/// SNAC export are asked for under the planned names, with the scratch folder as the temporary directory,
/// once each, and only when their output is not already there. Nothing is converted or exported.
/// </summary>
public class DerivedModelSetupTests
{
    private const string Maya1Source = "hf.co/maya-research/maya1:b1b9b38ca9decbfcfd6c98ea93dd502bfd0f9572";
    private const string Maya1Gguf = Maya1Source + "-gguf";
    private const string SnacSource = "hf.co/hubertsiuzdak/snac_24khz:d73ad176a12188fcf4f360ba3bf2c2fbbe8f58ec";
    private const string SnacOnnx = SnacSource + "-onnx";
    private const string QwenSource = "hf.co/Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign:5ecdb67327fd37bb2e042aab12ff7391903235d3";
    private const string QwenGguf = QwenSource + "-gguf";
    private const string VoxSource = "hf.co/openbmb/VoxCPM2:7936080b41163874f38610f46f438e2c0757f9fd";
    private const string VoxOnnx = VoxSource + "-onnx";

    private static readonly string[] VoxCpm2Files =
    {
        "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json", "voxcpm2.json",
        "voxcpm2_audio_vae_decoder.onnx", "voxcpm2_base_lm.onnx", "voxcpm2_heads.onnx", "voxcpm2_local_dit.onnx",
        "voxcpm2_local_encoder.onnx", "voxcpm2_residual_lm.onnx", "voxcpm2_text_embedding.onnx"
    };

    /// <summary>
    /// The shipped Maya1 setup converts the pinned maya-research/maya1 to GGUF and then exports the pinned
    /// SNAC decoder to ONNX through the SNAC route, under the planned names, replacing nothing, with the
    /// temporary directory in the store - and the preparer finds both in the store afterwards.
    /// </summary>
    [Fact]
    public async Task Maya1_setup_converts_and_exports_under_the_planned_names()
    {
        //Arrange
        using var folder = new TempDirectory();
        var store = new FakeBundleStore(folder.Path);
        RecordingModelStore recorder = RecordingModelStore.Create(out IModelStore modelStore);
        recorder.OnCall = call => store.AddPresent(call.OutputName);
        store.ModelStore = modelStore;
        AcquiredModel acquired = await AcquireAsync(store, SpeechModelCatalog.Maya1);
        var preparer = new ModelPreparer(store, ModelSetupRegistry.CreateDefault());
        var progress = new RecordingProgress<SetupProgress>();

        //Act
        PreparedModel prepared = await preparer.PrepareAsync(acquired, progress, TestContext.Current.CancellationToken);

        //Assert
        prepared.Outcome.Should().Be(SetupOutcome.Ran);
        recorder.Calls.Should().HaveCount(2);

        StoreCall convert = recorder.Calls[0];
        convert.Source.Should().Be(Maya1Source);
        convert.OutputName.Should().Be(Maya1Gguf);
        convert.Overwrite.Should().BeFalse();
        convert.Convert.Should().NotBeNull();
        convert.Convert.OutputType.Should().Be(GgufOutputType.Auto);
        convert.Convert.Architecture.Should().Be(CheckpointArchitecture.Auto);

        StoreCall export = recorder.Calls[1];
        export.Source.Should().Be(SnacSource);
        export.OutputName.Should().Be(SnacOnnx);
        export.Overwrite.Should().BeFalse();
        export.Export.Route.Should().Be(ExportRoute.SnacDecoder);
        export.Export.Precision.Should().Be(ExportOptions.DefaultPrecision);
        export.Export.AllowRemoteCode.Should().BeFalse();

        string scratchRoot = Path.Combine(folder.Path, ModelPreparer.ScratchFolderName);
        Path.TrimEndingDirectorySeparator(convert.TempPath).Should().StartWith(scratchRoot);
        Path.TrimEndingDirectorySeparator(export.TempPath).Should().StartWith(scratchRoot);
        Directory.Exists(scratchRoot).Should().BeFalse();

        prepared.FindComponent(ComponentRoles.SpeechModelGguf).StoreName.Should().Be(Maya1Gguf);
        prepared.FindComponent(ComponentRoles.AudioCodecOnnx).StoreName.Should().Be(SnacOnnx);

        IReadOnlyList<string> lines = progress.Reports.Select(report => report.ToString()).ToList();
        lines.Should().Contain("step 1 of 2: Maya1 converted to GGUF: writing " + Maya1Gguf);
        lines.Should().Contain("converting " + Maya1Source + " to GGUF: writing gguf");
        lines.Should().Contain("converting " + Maya1Source + " to GGUF: stored as " + Maya1Gguf);
        lines.Should().Contain("step 2 of 2: the SNAC 24 kHz decoder exported to ONNX: writing " + SnacOnnx);
        lines.Should().Contain("exporting " + SnacSource + " to ONNX (SnacDecoder): exporting");
        lines.Should().Contain(
            "exporting " + SnacSource + " to ONNX (SnacDecoder): stored as " + SnacOnnx + ": snac_decoder.json, snac_decoder.onnx");
        progress.Reports.Last().Status.Should().Be("done");
    }

    /// <summary>
    /// A run that finds the GGUF already there - a conversion that finished before the export failed or
    /// was cancelled - exports the SNAC decoder only.
    /// </summary>
    [Fact]
    public async Task Maya1_setup_skips_a_step_whose_output_is_already_there()
    {
        //Arrange
        using var folder = new TempDirectory();
        var store = new FakeBundleStore(folder.Path);
        RecordingModelStore recorder = RecordingModelStore.Create(out IModelStore modelStore);
        recorder.OnCall = call => store.AddPresent(call.OutputName);
        store.ModelStore = modelStore;
        store.AddPresent(Maya1Gguf);
        AcquiredModel acquired = await AcquireAsync(store, SpeechModelCatalog.Maya1);
        var preparer = new ModelPreparer(store, ModelSetupRegistry.CreateDefault());
        var progress = new RecordingProgress<SetupProgress>();

        //Act
        PreparedModel prepared = await preparer.PrepareAsync(acquired, progress, TestContext.Current.CancellationToken);

        //Assert
        prepared.Outcome.Should().Be(SetupOutcome.Ran);
        recorder.Calls.Select(call => call.OutputName).Should().Equal(SnacOnnx);
        progress.Reports.Select(report => report.ToString()).Should().Contain(
            "step 1 of 2: Maya1 converted to GGUF: already in the store as " + Maya1Gguf + "; skipped");
    }

    /// <summary>A broken copy under an output's name - a file of it missing - is replaced, which is the repair.</summary>
    [Fact]
    public async Task Maya1_setup_replaces_a_broken_copy_of_an_output()
    {
        //Arrange
        using var folder = new TempDirectory();
        var store = new FakeBundleStore(folder.Path);
        RecordingModelStore recorder = RecordingModelStore.Create(out IModelStore modelStore);
        recorder.OnCall = call => store.AddPresent(call.OutputName);
        store.ModelStore = modelStore;
        store.AddPresent(Maya1Gguf);
        store.AddIncomplete(SnacOnnx);
        AcquiredModel acquired = await AcquireAsync(store, SpeechModelCatalog.Maya1);
        var preparer = new ModelPreparer(store, ModelSetupRegistry.CreateDefault());

        //Act
        await preparer.PrepareAsync(acquired, null, TestContext.Current.CancellationToken);

        //Assert
        recorder.Calls.Should().HaveCount(1);
        recorder.Calls[0].OutputName.Should().Be(SnacOnnx);
        recorder.Calls[0].Overwrite.Should().BeTrue();
    }

    /// <summary>
    /// A conversion that fails is a setup failure that names the cause; the export after it is not tried, and
    /// the scratch folder still goes.
    /// </summary>
    [Fact]
    public async Task Maya1_setup_reports_a_failed_conversion_and_stops()
    {
        //Arrange
        using var folder = new TempDirectory();
        var store = new FakeBundleStore(folder.Path);
        RecordingModelStore recorder = RecordingModelStore.Create(out IModelStore modelStore);
        recorder.OnCall = _ => throw new NotSupportedException("rope scaling 'yarn' is not converted");
        store.ModelStore = modelStore;
        AcquiredModel acquired = await AcquireAsync(store, SpeechModelCatalog.Maya1);
        var preparer = new ModelPreparer(store, ModelSetupRegistry.CreateDefault());

        //Act
        Func<Task> act = () => preparer.PrepareAsync(acquired, null, TestContext.Current.CancellationToken);

        //Assert
        ModelManagementException thrown = (await act.Should().ThrowAsync<ModelManagementException>()).Which;
        thrown.Failure.Should().Be(ModelManagementFailure.SetupFailed);
        thrown.Message.Should().Be("setup for maya1 failed: rope scaling 'yarn' is not converted");
        recorder.Calls.Should().HaveCount(1);
        Directory.Exists(Path.Combine(folder.Path, ModelPreparer.ScratchFolderName)).Should().BeFalse();
    }

    /// <summary>Ctrl+C during a conversion travels out as a cancellation, not as a setup failure.</summary>
    [Fact]
    public async Task Maya1_setup_lets_a_cancellation_through()
    {
        //Arrange
        using var folder = new TempDirectory();
        using var cancellation = new CancellationTokenSource();
        var store = new FakeBundleStore(folder.Path);
        RecordingModelStore recorder = RecordingModelStore.Create(out IModelStore modelStore);
        recorder.OnCall = _ =>
        {
            cancellation.Cancel();
            cancellation.Token.ThrowIfCancellationRequested();
        };
        store.ModelStore = modelStore;
        AcquiredModel acquired = await AcquireAsync(store, SpeechModelCatalog.Maya1);
        var preparer = new ModelPreparer(store, ModelSetupRegistry.CreateDefault());

        //Act
        Func<Task> act = () => preparer.PrepareAsync(acquired, null, cancellation.Token);

        //Assert
        await act.Should().ThrowAsync<OperationCanceledException>();
        Directory.Exists(Path.Combine(folder.Path, ModelPreparer.ScratchFolderName)).Should().BeFalse();
    }

    /// <summary>A store that gives the setup nothing to convert with is a setup failure that says so.</summary>
    [Fact]
    public async Task Maya1_setup_without_a_store_to_convert_with_fails_and_says_why()
    {
        //Arrange
        using var folder = new TempDirectory();
        var store = new FakeBundleStore(folder.Path);
        AcquiredModel acquired = await AcquireAsync(store, SpeechModelCatalog.Maya1);
        var preparer = new ModelPreparer(store, ModelSetupRegistry.CreateDefault());

        //Act
        Func<Task> act = () => preparer.PrepareAsync(acquired, null, TestContext.Current.CancellationToken);

        //Assert
        ModelManagementException thrown = (await act.Should().ThrowAsync<ModelManagementException>()).Which;
        thrown.Failure.Should().Be(ModelManagementFailure.SetupFailed);
        thrown.Message.Should().Contain("there is no model store to convert or export with");
    }

    /// <summary>
    /// A step's own configuration may set what the model needs, but never the output name or whether to
    /// replace: those are the setup's, so that the preparer finds what it planned.
    /// </summary>
    [Fact]
    public async Task Steps_keep_their_own_output_name_whatever_the_configuration_sets()
    {
        //Arrange
        using var folder = new TempDirectory();
        var store = new FakeBundleStore(folder.Path);
        RecordingModelStore recorder = RecordingModelStore.Create(out IModelStore modelStore);
        recorder.OnCall = call => store.AddPresent(call.OutputName);
        store.ModelStore = modelStore;
        var setup = new DerivedModelSetup(
            SpeechModelCatalog.Maya1Name,
            new GgufConversionStep(
                ComponentRoles.SpeechModel,
                ComponentRoles.SpeechModelGguf,
                configure: options =>
                {
                    options.Architecture = CheckpointArchitecture.Llama;
                    options.OutputName = "hf.co/someone/else:gguf";
                    options.Overwrite = true;
                }),
            new OnnxExportStep(
                ComponentRoles.AudioCodec,
                ComponentRoles.AudioCodecOnnx,
                ExportRoute.SnacDecoder,
                configure: options => options.Route = ExportRoute.PublisherOnnx));
        AcquiredModel acquired = await AcquireAsync(store, SpeechModelCatalog.Maya1);
        var preparer = new ModelPreparer(store, new ModelSetupRegistry(new IModelSetup[] { setup }));

        //Act
        await preparer.PrepareAsync(acquired, null, TestContext.Current.CancellationToken);

        //Assert
        recorder.Calls[0].Convert.Architecture.Should().Be(CheckpointArchitecture.Llama);
        recorder.Calls[0].OutputName.Should().Be(Maya1Gguf);
        recorder.Calls[0].Overwrite.Should().BeFalse();
        recorder.Calls[1].Export.Route.Should().Be(ExportRoute.SnacDecoder);
    }

    /// <summary>A step's default description, and its plan for a model that has no repository in its role.</summary>
    [Fact]
    public void Steps_plan_from_the_pinned_repository_of_their_role()
    {
        //Arrange
        var gguf = new GgufConversionStep(ComponentRoles.SpeechModel, ComponentRoles.SpeechModelGguf);
        var onnx = new OnnxExportStep(ComponentRoles.AudioCodec, ComponentRoles.AudioCodecOnnx, ExportRoute.SnacDecoder);
        var onnxInt8 = new OnnxExportStep(
            ComponentRoles.AudioCodec, ComponentRoles.AudioCodecOnnx, ExportRoute.SnacDecoder, suffix: "onnx-int8");

        //Act
        DerivedModel planned = gguf.Plan(SpeechModelCatalog.Maya1);
        DerivedModel exported = onnx.Plan(SpeechModelCatalog.Maya1);
        Action noCodec = () => onnx.Plan(SpeechModelCatalog.VoxCpm2);

        //Assert
        planned.StoreName.Should().Be(Maya1Gguf);
        planned.SourceStoreName.Should().Be(Maya1Source);
        planned.Description.Should().Be("Maya1 converted to GGUF");
        exported.Description.Should().Be("hubertsiuzdak/snac_24khz exported to ONNX");
        onnxInt8.Plan(SpeechModelCatalog.Maya1).StoreName.Should().Be(SnacSource + "-onnx-int8");
        noCodec.Should().Throw<ArgumentException>().WithMessage("*voxcpm2 has no repository in the role 'audio-codec'*");
    }

    /// <summary>A setup needs a model name and at least one step, and two steps cannot write the same role.</summary>
    [Fact]
    public void DerivedModelSetup_refuses_a_setup_it_could_not_run()
    {
        //Arrange
        var gguf = new GgufConversionStep(ComponentRoles.SpeechModel, ComponentRoles.SpeechModelGguf);

        //Act
        Action noName = () => new DerivedModelSetup(" ", gguf);
        Action noSteps = () => new DerivedModelSetup("maya1");
        Action twice = () => new DerivedModelSetup("maya1", gguf, gguf);

        //Assert
        noName.Should().Throw<ArgumentException>();
        noSteps.Should().Throw<ArgumentException>();
        twice.Should().Throw<ArgumentException>().WithMessage("*write the role 'speech-model-gguf'*");
    }

    /// <summary>A pending setup plans what it is given, and refuses to run.</summary>
    [Fact]
    public async Task PendingModelSetup_plans_what_it_is_given_and_refuses_to_run()
    {
        //Arrange
        IReadOnlyList<DerivedModel> plan = ModelSetupRegistry.CreateDefault().Find("maya1").PlanOutputs(SpeechModelCatalog.Maya1);
        var pending = new PendingModelSetup("maya1", _ => plan);

        //Act
        Func<Task> act = () => pending.RunAsync(null, TestContext.Current.CancellationToken);

        //Assert
        pending.PlanOutputs(SpeechModelCatalog.Maya1).Should().BeSameAs(plan);
        new PendingModelSetup("voxcpm2").PlanOutputs(SpeechModelCatalog.VoxCpm2).Should().BeEmpty();
        (await act.Should().ThrowAsync<ModelManagementException>())
            .Which.Failure.Should().Be(ModelManagementFailure.SetupNotImplemented);
    }

    /// <summary>The context answers what the store held under each output before the setup started.</summary>
    [Fact]
    public async Task ModelSetupContext_answers_what_was_there_before()
    {
        //Arrange
        using var folder = new TempDirectory();
        var store = new FakeBundleStore(folder.Path);
        AcquiredModel acquired = await AcquireAsync(store, SpeechModelCatalog.Maya1);
        IReadOnlyList<DerivedModel> outputs = ModelSetupRegistry.CreateDefault().Find("maya1").PlanOutputs(SpeechModelCatalog.Maya1);
        StoredModelInspection gguf = StoredModelInspection.Missing(outputs[0].StoreName);
        StoredModelInspection onnx = StoredModelInspection.Missing(outputs[1].StoreName, "is gone");

        //Act
        var context = new ModelSetupContext(acquired, outputs, null, folder.Path, null, new[] { gguf, onnx });
        var unknown = new ModelSetupContext(acquired, outputs, null, folder.Path, null);
        Action mismatched = () => new ModelSetupContext(acquired, outputs, null, folder.Path, null, new[] { gguf });

        //Assert
        context.FindExisting(outputs[1]).Should().BeSameAs(onnx);
        context.FindExisting(null).Should().BeNull();
        unknown.FindExisting(outputs[0]).Should().BeNull();
        mismatched.Should().Throw<ArgumentException>();
    }

    /// <summary>
    /// The shipped Qwen3-TTS setup is ONE conversion of the pinned checkpoint, under the planned name, with every
    /// option but the name read from the checkpoint (as the copy already in the store was made), the temporary
    /// directory in the store - and its report names the projector the conversion wrote beside the talker. The
    /// part the runner is handed carries the talker and the projector.
    /// </summary>
    [Fact]
    public async Task Qwen3Tts_setup_converts_to_a_talker_and_a_projector_under_the_planned_name()
    {
        //Arrange
        using var folder = new TempDirectory();
        var store = new FakeBundleStore(folder.Path);
        RecordingModelStore recorder = RecordingModelStore.Create(out IModelStore modelStore);
        recorder.ConvertResult = StoreResults.Convert(
            QwenGguf, CheckpointArchitecture.Qwen3Tts, 403, 3_472_594_112L, GgufOutputType.BF16, 360, 676_507_776L);
        recorder.OnCall = call => store.AddPresentGguf(call.OutputName, "/fake/blobs/talker", "/fake/blobs/projector");
        store.ModelStore = modelStore;
        AcquiredModel acquired = await AcquireAsync(store, SpeechModelCatalog.Qwen3TtsVoiceDesign);
        var preparer = new ModelPreparer(store, ModelSetupRegistry.CreateDefault());
        var progress = new RecordingProgress<SetupProgress>();

        //Act
        PreparedModel prepared = await preparer.PrepareAsync(acquired, progress, TestContext.Current.CancellationToken);

        //Assert
        prepared.Outcome.Should().Be(SetupOutcome.Ran);
        recorder.Calls.Should().HaveCount(1);
        StoreCall convert = recorder.Calls[0];
        convert.Source.Should().Be(QwenSource);
        convert.OutputName.Should().Be(QwenGguf);
        convert.Overwrite.Should().BeFalse();
        convert.Export.Should().BeNull();
        convert.Convert.OutputType.Should().Be(GgufOutputType.Auto);
        convert.Convert.Architecture.Should().Be(CheckpointArchitecture.Auto);
        convert.Convert.AddedSpecialTokens.Should().BeNull();
        Path.TrimEndingDirectorySeparator(convert.TempPath)
            .Should().StartWith(Path.Combine(folder.Path, ModelPreparer.ScratchFolderName));

        PreparedComponent gguf = prepared.FindComponent(ComponentRoles.SpeechModelGguf);
        gguf.StoreName.Should().Be(QwenGguf);
        gguf.IsDerived.Should().BeTrue();
        gguf.ModelPath.Should().Be("/fake/blobs/talker");
        gguf.ProjectorPaths.Should().Equal("/fake/blobs/projector");

        IReadOnlyList<string> lines = progress.Reports.Select(report => report.ToString()).ToList();
        lines.Should().Contain(
            "step 1 of 1: Qwen3-TTS 1.7B VoiceDesign converted to GGUF (talker and projector): writing " + QwenGguf);
        lines.Should().Contain("converting " + QwenSource + " to GGUF: writing gguf");
        lines.Should().Contain("converting " + QwenSource + " to GGUF: stored as " + QwenGguf
            + ": 403 tensors, BF16, 3.47 GB; projector 360 tensors, 676.5 MB (read as Qwen3Tts)");
        progress.Reports.Last().Status.Should().Be("done");
    }

    /// <summary>
    /// The shipped VoxCPM2 setup is ONE export of the pinned checkpoint through the VoxCPM2 route AT INT8 - not
    /// the route's fp32 default, a 9.2 GB bundle a 16 GB machine cannot run - under the planned name, starting
    /// no Python, and says the precision in its report.
    /// </summary>
    [Fact]
    public async Task VoxCpm2_setup_exports_at_int8_under_the_planned_name()
    {
        //Arrange
        using var folder = new TempDirectory();
        var store = new FakeBundleStore(folder.Path);
        RecordingModelStore recorder = RecordingModelStore.Create(out IModelStore modelStore);
        recorder.ExportFiles = VoxCpm2Files;
        recorder.OnCall = call => store.AddPresent(call.OutputName);
        store.ModelStore = modelStore;
        AcquiredModel acquired = await AcquireAsync(store, SpeechModelCatalog.VoxCpm2);
        var preparer = new ModelPreparer(store, ModelSetupRegistry.CreateDefault());
        var progress = new RecordingProgress<SetupProgress>();

        //Act
        PreparedModel prepared = await preparer.PrepareAsync(acquired, progress, TestContext.Current.CancellationToken);

        //Assert
        prepared.Outcome.Should().Be(SetupOutcome.Ran);
        recorder.Calls.Should().HaveCount(1);
        StoreCall export = recorder.Calls[0];
        export.Source.Should().Be(VoxSource);
        export.OutputName.Should().Be(VoxOnnx);
        export.Overwrite.Should().BeFalse();
        export.Convert.Should().BeNull();
        export.Export.Route.Should().Be(ExportRoute.VoxCpm2);
        export.Export.Precision.Should().Be("int8");
        export.Export.Precision.Should().Be(ModelSetupRegistry.VoxCpm2Precision);
        export.Export.AllowRemoteCode.Should().BeFalse();
        export.Export.AllowUnpatchedTransformers.Should().BeFalse();
        Path.TrimEndingDirectorySeparator(export.TempPath)
            .Should().StartWith(Path.Combine(folder.Path, ModelPreparer.ScratchFolderName));

        prepared.FindComponent(ComponentRoles.SpeechModelOnnx).StoreName.Should().Be(VoxOnnx);
        prepared.FindComponent(ComponentRoles.SpeechModel).StoreName.Should().Be(VoxSource);

        IReadOnlyList<string> lines = progress.Reports.Select(report => report.ToString()).ToList();
        lines.Should().Contain("step 1 of 1: VoxCPM2 exported to ONNX (int8): writing " + VoxOnnx);
        lines.Should().Contain("exporting " + VoxSource + " to ONNX (VoxCpm2, int8): exporting");
        lines.Should().Contain("exporting " + VoxSource + " to ONNX (VoxCpm2, int8): stored as " + VoxOnnx + ": "
            + string.Join(", ", VoxCpm2Files));
    }

    /// <summary>A broken copy under either model's output name is replaced, which is the repair.</summary>
    [Theory]
    [InlineData("qwen3-tts-voicedesign", QwenGguf)]
    [InlineData("voxcpm2", VoxOnnx)]
    public async Task Qwen3Tts_and_VoxCpm2_setups_replace_a_broken_copy(string modelName, string output)
    {
        //Arrange
        using var folder = new TempDirectory();
        var store = new FakeBundleStore(folder.Path);
        RecordingModelStore recorder = RecordingModelStore.Create(out IModelStore modelStore);
        recorder.OnCall = call => store.AddPresent(call.OutputName);
        store.ModelStore = modelStore;
        store.AddIncomplete(output);
        AcquiredModel acquired = await AcquireAsync(store, SpeechModelCatalog.Find(modelName));
        var preparer = new ModelPreparer(store, ModelSetupRegistry.CreateDefault());

        //Act
        await preparer.PrepareAsync(acquired, null, TestContext.Current.CancellationToken);

        //Assert
        recorder.Calls.Should().HaveCount(1);
        recorder.Calls[0].OutputName.Should().Be(output);
        recorder.Calls[0].Overwrite.Should().BeTrue();
    }

    /// <summary>A Qwen3-TTS conversion that fails is a setup failure that names the model and the cause.</summary>
    [Fact]
    public async Task Qwen3Tts_setup_reports_a_failed_conversion()
    {
        //Arrange
        using var folder = new TempDirectory();
        var store = new FakeBundleStore(folder.Path);
        RecordingModelStore recorder = RecordingModelStore.Create(out IModelStore modelStore);
        recorder.OnCall = _ => throw new CheckpointFormatException("speech_tokenizer/model.safetensors is truncated");
        store.ModelStore = modelStore;
        AcquiredModel acquired = await AcquireAsync(store, SpeechModelCatalog.Qwen3TtsVoiceDesign);
        var preparer = new ModelPreparer(store, ModelSetupRegistry.CreateDefault());

        //Act
        Func<Task> act = () => preparer.PrepareAsync(acquired, null, TestContext.Current.CancellationToken);

        //Assert
        ModelManagementException thrown = (await act.Should().ThrowAsync<ModelManagementException>()).Which;
        thrown.Failure.Should().Be(ModelManagementFailure.SetupFailed);
        thrown.Message.Should().StartWith("setup for qwen3-tts-voicedesign failed: ");
        thrown.Message.Should().Contain("speech_tokenizer/model.safetensors is truncated");
    }

    /// <summary>A conversion's report names the projector only when the conversion wrote one.</summary>
    [Fact]
    public void GgufConversionStep_describes_the_projector_only_when_there_is_one()
    {
        //Arrange
        ConvertResult maya1 = StoreResults.Convert(
            Maya1Gguf, CheckpointArchitecture.Llama, 291, 6_601_000_000L, GgufOutputType.BF16);
        ConvertResult qwen = StoreResults.Convert(
            QwenGguf, CheckpointArchitecture.Qwen3Tts, 403, 3_472_594_112L, GgufOutputType.BF16, 360, 676_507_776L);

        //Act
        string single = GgufConversionStep.DescribeResult(maya1);
        string pair = GgufConversionStep.DescribeResult(qwen);

        //Assert
        single.Should().Be("stored as " + Maya1Gguf + ": 291 tensors, BF16, 6.60 GB (read as Llama)");
        pair.Should().Be("stored as " + QwenGguf + ": 403 tensors, BF16, 3.47 GB; projector 360 tensors, 676.5 MB (read as Qwen3Tts)");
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
