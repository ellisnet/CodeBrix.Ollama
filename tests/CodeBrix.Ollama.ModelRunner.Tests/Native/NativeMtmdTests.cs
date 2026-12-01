using System;
using System.IO;
using System.Runtime.InteropServices;
using System.Threading.Tasks;
using SilverAssertions;
using Xunit;

namespace CodeBrix.Ollama.ModelRunner.Tests;

/// <summary>
/// The libmtmd and extended-batch binding the Qwen3-TTS driver uses: every mirrored structure's size and
/// offsets against the C compiler, the enumerations' values, the defaults the library writes read back through
/// the mirrors, the two entry points llama-native-tools patch 001 exports, and the projector loader's refusal
/// of a file that is not a projector.
/// </summary>
/// <remarks>
/// The numbers are llama.cpp b12891's, measured with <c>sizeof</c> and <c>offsetof</c> (clang 21) against the
/// vendored include/llama.h and tools/mtmd/mtmd.h on 2026-12-01, the same on arm64 and on x86_64 (built for
/// x86_64 and run under Rosetta 2). As in <see cref="NativeDefaultsTests"/>, the defaults read back are the
/// layout proof the numbers alone cannot give: a field in the wrong place reads garbage, not the header's value.
/// </remarks>
public sealed class NativeMtmdTests
{
    /// <summary>The mirrored structures are the sizes the C ABI gives them on a 64-bit platform.</summary>
    [Fact]
    public unsafe void Structure_sizes_match_the_c_abi()
    {
        //Act and assert
        sizeof(LlamaEmbd).Should().Be(24);
        sizeof(MtmdContextParams).Should().Be(96);
        sizeof(MtmdGenAudioInfo).Should().Be(32);
        sizeof(MtmdGenStateParams).Should().Be(4);
        sizeof(MtmdGenInp).Should().Be(112);
        sizeof(MtmdGenOut).Should().Be(64);
        sizeof(LlamaProcessType).Should().Be(4);
        sizeof(MtmdGenAudioType).Should().Be(4);
        sizeof(MtmdGenProcessType).Should().Be(4);
    }

    /// <summary>Every field sits at the offset the C compiler gives it.</summary>
    [Fact]
    public void Every_field_sits_at_the_c_offset()
    {
        //Act and assert
        Offset<LlamaEmbd>(nameof(LlamaEmbd.Data)).Should().Be(0);
        Offset<LlamaEmbd>(nameof(LlamaEmbd.NRows)).Should().Be(8);
        Offset<LlamaEmbd>(nameof(LlamaEmbd.NEmbd)).Should().Be(16);

        Offset<MtmdContextParams>(nameof(MtmdContextParams.UseGpu)).Should().Be(0);
        Offset<MtmdContextParams>(nameof(MtmdContextParams.Device)).Should().Be(8);
        Offset<MtmdContextParams>(nameof(MtmdContextParams.PrintTimings)).Should().Be(16);
        Offset<MtmdContextParams>(nameof(MtmdContextParams.NThreads)).Should().Be(20);
        Offset<MtmdContextParams>(nameof(MtmdContextParams.ImageMarker)).Should().Be(24);
        Offset<MtmdContextParams>(nameof(MtmdContextParams.MediaMarker)).Should().Be(32);
        Offset<MtmdContextParams>(nameof(MtmdContextParams.FlashAttnType)).Should().Be(40);
        Offset<MtmdContextParams>(nameof(MtmdContextParams.Warmup)).Should().Be(44);
        Offset<MtmdContextParams>(nameof(MtmdContextParams.ImageMinTokens)).Should().Be(48);
        Offset<MtmdContextParams>(nameof(MtmdContextParams.ImageMaxTokens)).Should().Be(52);
        Offset<MtmdContextParams>(nameof(MtmdContextParams.CbEval)).Should().Be(56);
        Offset<MtmdContextParams>(nameof(MtmdContextParams.CbEvalUserData)).Should().Be(64);
        Offset<MtmdContextParams>(nameof(MtmdContextParams.BatchMaxTokens)).Should().Be(72);
        Offset<MtmdContextParams>(nameof(MtmdContextParams.ProgressCallback)).Should().Be(80);
        Offset<MtmdContextParams>(nameof(MtmdContextParams.ProgressCallbackUserData)).Should().Be(88);

        Offset<MtmdGenAudioInfo>(nameof(MtmdGenAudioInfo.Type)).Should().Be(0);
        Offset<MtmdGenAudioInfo>(nameof(MtmdGenAudioInfo.SampleRate)).Should().Be(4);
        Offset<MtmdGenAudioInfo>(nameof(MtmdGenAudioInfo.NChannels)).Should().Be(8);
        Offset<MtmdGenAudioInfo>(nameof(MtmdGenAudioInfo.ModelVariant)).Should().Be(16);
        Offset<MtmdGenAudioInfo>(nameof(MtmdGenAudioInfo.NVoices)).Should().Be(24);

        Offset<MtmdGenStateParams>(nameof(MtmdGenStateParams.Seed)).Should().Be(0);

        Offset<MtmdGenInp>(nameof(MtmdGenInp.Type)).Should().Be(0);
        Offset<MtmdGenInp>(nameof(MtmdGenInp.Code0)).Should().Be(4);
        Offset<MtmdGenInp>(nameof(MtmdGenInp.Embd)).Should().Be(8);
        Offset<MtmdGenInp>(nameof(MtmdGenInp.TopK)).Should().Be(16);
        Offset<MtmdGenInp>(nameof(MtmdGenInp.TopP)).Should().Be(20);
        Offset<MtmdGenInp>(nameof(MtmdGenInp.Temp)).Should().Be(24);
        Offset<MtmdGenInp>(nameof(MtmdGenInp.PenaltyRepeat)).Should().Be(28);
        Offset<MtmdGenInp>(nameof(MtmdGenInp.PenaltyLastN)).Should().Be(32);
        Offset<MtmdGenInp>(nameof(MtmdGenInp.Codes)).Should().Be(40);
        Offset<MtmdGenInp>(nameof(MtmdGenInp.NCodes)).Should().Be(48);
        Offset<MtmdGenInp>(nameof(MtmdGenInp.Feats)).Should().Be(56);
        Offset<MtmdGenInp>(nameof(MtmdGenInp.NFeats)).Should().Be(64);
        Offset<MtmdGenInp>(nameof(MtmdGenInp.Speed)).Should().Be(72);
        Offset<MtmdGenInp>(nameof(MtmdGenInp.BackboneState)).Should().Be(80);
        Offset<MtmdGenInp>(nameof(MtmdGenInp.BackboneStateSize)).Should().Be(88);
        Offset<MtmdGenInp>(nameof(MtmdGenInp.BackboneNPast)).Should().Be(96);
        Offset<MtmdGenInp>(nameof(MtmdGenInp.NSteps)).Should().Be(100);
        Offset<MtmdGenInp>(nameof(MtmdGenInp.CfgScale)).Should().Be(104);

        Offset<MtmdGenOut>(nameof(MtmdGenOut.Codes)).Should().Be(0);
        Offset<MtmdGenOut>(nameof(MtmdGenOut.NCodes)).Should().Be(8);
        Offset<MtmdGenOut>(nameof(MtmdGenOut.Feats)).Should().Be(16);
        Offset<MtmdGenOut>(nameof(MtmdGenOut.NFeats)).Should().Be(24);
        Offset<MtmdGenOut>(nameof(MtmdGenOut.Embd)).Should().Be(32);
        Offset<MtmdGenOut>(nameof(MtmdGenOut.IsEos)).Should().Be(40);
        Offset<MtmdGenOut>(nameof(MtmdGenOut.Audio)).Should().Be(48);
        Offset<MtmdGenOut>(nameof(MtmdGenOut.NSamples)).Should().Be(56);
    }

    /// <summary>The enumerations carry the header's values.</summary>
    [Fact]
    public void Enumerations_carry_the_header_values()
    {
        //Act and assert
        ((int)LlamaProcessType.Encode).Should().Be(0);
        ((int)LlamaProcessType.Decode).Should().Be(1);
        ((int)MtmdGenAudioType.None).Should().Be(0);
        ((int)MtmdGenAudioType.Qwen3Tts).Should().Be(1);
        ((int)MtmdGenAudioType.VoxCpm2).Should().Be(14);
        ((int)MtmdGenProcessType.GenCode).Should().Be(0);
        ((int)MtmdGenProcessType.GenWav).Should().Be(1);
        ((int)LlamaRopeType.IMRope).Should().Be(40);
    }

    /// <summary>The context defaults read back through the mirror are the ones <c>mtmd_context_params_default</c> writes.</summary>
    [Fact]
    public unsafe void ContextParams_are_the_libraries_defaults()
    {
        //Arrange
        NativeLibraryLoader.EnsureLoaded();

        //Act
        MtmdContextParams defaults = NativeMethods.mtmd_context_params_default();

        //Assert
        defaults.UseGpu.Should().Be((byte)1);
        ((IntPtr)defaults.Device).Should().Be(IntPtr.Zero);
        defaults.PrintTimings.Should().Be((byte)1);
        defaults.NThreads.Should().Be(4);
        ((IntPtr)defaults.ImageMarker).Should().Be(IntPtr.Zero);
        NativeLibraryLoader.ReadUtf8(defaults.MediaMarker).Should().Be("<__media__>");
        defaults.FlashAttnType.Should().Be(LlamaFlashAttnType.Auto);
        defaults.Warmup.Should().Be((byte)1);
        defaults.ImageMinTokens.Should().Be(-1);
        defaults.ImageMaxTokens.Should().Be(-1);
        ((IntPtr)defaults.CbEval).Should().Be(IntPtr.Zero);
        ((IntPtr)defaults.CbEvalUserData).Should().Be(IntPtr.Zero);
        defaults.BatchMaxTokens.Should().Be(1024);
        ((IntPtr)defaults.ProgressCallback).Should().Be(IntPtr.Zero);
        ((IntPtr)defaults.ProgressCallbackUserData).Should().Be(IntPtr.Zero);
    }

    /// <summary>A generation state's default seed is the "random" sentinel the driver never passes.</summary>
    [Fact]
    public void GenStateParams_default_to_a_random_seed()
    {
        //Arrange
        NativeLibraryLoader.EnsureLoaded();

        //Act
        MtmdGenStateParams defaults = NativeMethods.mtmd_gen_state_params_default();

        //Assert
        defaults.Seed.Should().Be(uint.MaxValue);
        defaults.Seed.Should().Be(SpeechSeed.Reserved);
    }

    /// <summary>
    /// The shipped library exports every entry point the driver binds - among them the two token-embedding
    /// getters only patch 001 makes C-callable - under its plain C name.
    /// </summary>
    [Theory]
    [InlineData("llama_model_get_tok_embd")]
    [InlineData("llama_model_get_tok_embd_rows")]
    [InlineData("llama_batch_ext_init")]
    [InlineData("llama_batch_ext_free")]
    [InlineData("llama_batch_ext_clear")]
    [InlineData("llama_batch_ext_add_embd")]
    [InlineData("llama_batch_ext_set_pos")]
    [InlineData("llama_batch_ext_set_output_logits")]
    [InlineData("llama_process")]
    [InlineData("mtmd_context_params_default")]
    [InlineData("mtmd_init_from_file")]
    [InlineData("mtmd_free")]
    [InlineData("mtmd_support_audio")]
    [InlineData("mtmd_gen_audio_get_info")]
    [InlineData("mtmd_gen_state_params_default")]
    [InlineData("mtmd_gen_state_init")]
    [InlineData("mtmd_gen_state_free")]
    [InlineData("mtmd_gen_state_reset")]
    [InlineData("mtmd_gen_inp_default")]
    [InlineData("mtmd_gen_audio_process")]
    [InlineData("mtmd_helper_log_set")]
    public void The_library_exports_the_entry_point(string name)
    {
        //Arrange
        NativeLibraryLoader.EnsureLoaded();
        IntPtr library = NativeLibrary.Load(NativeLibraryLoader.LoadedPath);

        //Act
        bool found = NativeLibrary.TryGetExport(library, name, out IntPtr address);

        //Assert
        found.Should().BeTrue();
        address.Should().NotBe(IntPtr.Zero);
    }

    /// <summary>
    /// The projector loader answers a file that is not a projector - here the conformance model, a llama GGUF -
    /// and a file that does not exist with a null context rather than ending the process, which is what the
    /// driver's load relies on to report it.
    /// </summary>
    [Fact]
    public async Task The_projector_loader_refuses_a_file_that_is_not_a_projector()
    {
        //Arrange
        string missing = Path.Combine(Path.GetTempPath(), "codebrix-no-such-mmproj-" + Guid.NewGuid().ToString("N") + ".gguf");
        IRunningModel loaded = await ModelRunner.LoadAsync(new ModelRunnerOptions
        {
            ModelPath = TestVectors.ConformanceModelPath,
            ContextSize = 64,
            GpuLayers = 0,
        }, TestContext.Current.CancellationToken);
        RunningModel model = (RunningModel)loaded;

        try
        {
            NativeLog.InstallMultimodal();

            //Act
            (IntPtr notProjector, IntPtr absent) = await model.SetUpOnWorkerAsync(handles =>
            {
                MtmdContextParams parameters = NativeMethods.mtmd_context_params_default();
                parameters.UseGpu = 0;
                parameters.PrintTimings = 0;
                IntPtr first = NativeMethods.mtmd_init_from_file(TestVectors.ConformanceModelPath, handles.Model, parameters);
                IntPtr second = NativeMethods.mtmd_init_from_file(missing, handles.Model, parameters);
                if (first != IntPtr.Zero) NativeMethods.mtmd_free(first);
                if (second != IntPtr.Zero) NativeMethods.mtmd_free(second);
                return (first, second);
            });

            //Assert
            notProjector.Should().Be(IntPtr.Zero);
            absent.Should().Be(IntPtr.Zero);
        }
        finally
        {
            await model.DisposeAsync();
        }
    }

    /// <summary>
    /// The token-embedding getter reads the rows of the conformance model's table that are asked for, in order,
    /// and agrees with the whole-table getter; a token outside the table gets nothing.
    /// </summary>
    [Fact]
    public async Task Token_embedding_rows_are_the_tables_rows()
    {
        //Arrange
        IRunningModel loaded = await ModelRunner.LoadAsync(new ModelRunnerOptions
        {
            ModelPath = TestVectors.ConformanceModelPath,
            ContextSize = 64,
            GpuLayers = 0,
        }, TestContext.Current.CancellationToken);
        RunningModel model = (RunningModel)loaded;

        try
        {
            //Act
            (float[] table, float[] rows, uint outside, int width) = await model.SetUpOnWorkerAsync(handles => ReadRows(handles.Model));

            //Assert
            width.Should().Be(32);
            rows.Length.Should().Be(3 * width);
            for (int j = 0; j < width; j++)
            {
                rows[j].Should().Be(table[5 * width + j]);
                rows[width + j].Should().Be(table[0 * width + j]);
                rows[2 * width + j].Should().Be(table[63 * width + j]);
            }

            outside.Should().Be(0u);
        }
        finally
        {
            await model.DisposeAsync();
        }
    }

    private static unsafe (float[] Table, float[] Rows, uint Outside, int Width) ReadRows(IntPtr model)
    {
        int width = NativeMethods.llama_model_n_embd_inp(model);
        uint count = NativeMethods.llama_model_get_tok_embd(model, null);
        float[] table = new float[count];
        float[] rows = new float[3 * width];
        int[] tokens = { 5, 0, 63 };
        int[] bad = { 64 };
        float[] scratch = new float[width];
        uint outside;

        fixed (float* t = table)
        fixed (float* r = rows)
        fixed (int* ids = tokens)
        fixed (int* badIds = bad)
        fixed (float* s = scratch)
        {
            NativeMethods.llama_model_get_tok_embd(model, t).Should().Be(count);
            NativeMethods.llama_model_get_tok_embd_rows(model, ids, 3, r).Should().Be((uint)(3 * width));
            outside = NativeMethods.llama_model_get_tok_embd_rows(model, badIds, 1, s);
        }

        return (table, rows, outside, width);
    }

    private static int Offset<T>(string field) where T : struct => (int)Marshal.OffsetOf<T>(field);
}
