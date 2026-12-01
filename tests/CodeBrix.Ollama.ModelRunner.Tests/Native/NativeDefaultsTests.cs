using System;
using System.Runtime.InteropServices;
using SilverAssertions;
using Xunit;

namespace CodeBrix.Ollama.ModelRunner.Tests;

/// <summary>
/// Covers the parameter structures the library hands back as its defaults.
/// </summary>
/// <remarks>
/// This is the layout proof. The engine writes these structures field by field in C; if this binding's
/// declarations were the wrong size, in the wrong order or had the wrong types, the values read back here
/// would be garbage rather than the header's documented defaults. Checking the whole of both structures -
/// including the fields at the very end, which is where a missing field would show - is what makes the
/// check worth something.
/// </remarks>
public sealed class NativeDefaultsTests
{
    /// <summary>The structures are the sizes the C ABI gives them on a 64-bit platform.</summary>
    /// <remarks>
    /// The numbers are llama.cpp b12891's, measured with <c>sizeof</c> and <c>offsetof</c> in C against the
    /// vendored headers on 2026-11-30. Five structures grew at that re-vendor - model parameters (72 to 80, the
    /// lazy mode), context parameters (160 to 176: outputs per sequence and the expert cache in, the defrag
    /// threshold out), quantize parameters (56 to 136, ten new fields), the sampler interface (80 to 96, two
    /// new members) and the context counters (48 to 56) - and the device capabilities grew from four bytes to
    /// six without changing the size of the device properties around them.
    /// </remarks>
    [Fact]
    public unsafe void Structure_sizes_match_the_c_abi()
    {
        //Act and assert
        sizeof(LlamaModelParams).Should().Be(80);
        sizeof(LlamaContextParams).Should().Be(176);
        sizeof(LlamaBatch).Should().Be(56);
        sizeof(LlamaTokenData).Should().Be(12);
        sizeof(LlamaTokenDataArray).Should().Be(32);
        sizeof(LlamaModelKvOverride).Should().Be(264);
        sizeof(LlamaModelQuantizeParams).Should().Be(136);
        sizeof(LlamaPerfContextData).Should().Be(56);
        sizeof(LlamaSamplerSeqConfig).Should().Be(16);
        sizeof(GgmlBackendDevCaps).Should().Be(6);
        sizeof(GgmlBackendDevProps).Should().Be(56);
        sizeof(LlamaSamplerInterface).Should().Be(96);
        sizeof(LlamaOptParams).Should().Be(48);
        sizeof(GgufInitParams).Should().Be(16);
        sizeof(LlamaPerfSamplerData).Should().Be(16);
    }

    /// <summary>The fields that moved at the b12891 re-vendor sit at the offsets the C compiler gives them.</summary>
    /// <remarks>
    /// A size check alone would pass a structure with two fields swapped or a field in the wrong place, so the
    /// fields that were added, removed or pushed along by the re-vendor are pinned here by offset as well -
    /// every value is the C compiler's <c>offsetof</c> against the vendored headers.
    /// </remarks>
    [Fact]
    public void Moved_fields_sit_at_the_c_offsets()
    {
        //Act and assert
        Offset<LlamaModelParams>(nameof(LlamaModelParams.LoadMode)).Should().Be(24);
        Offset<LlamaModelParams>(nameof(LlamaModelParams.LazyMode)).Should().Be(28);
        Offset<LlamaModelParams>(nameof(LlamaModelParams.MainGpu)).Should().Be(32);
        Offset<LlamaModelParams>(nameof(LlamaModelParams.KvOverrides)).Should().Be(64);
        Offset<LlamaModelParams>(nameof(LlamaModelParams.VocabOnly)).Should().Be(72);
        Offset<LlamaModelParams>(nameof(LlamaModelParams.LoadMtp)).Should().Be(77);

        Offset<LlamaContextParams>(nameof(LlamaContextParams.NOutputsMax)).Should().Be(20);
        Offset<LlamaContextParams>(nameof(LlamaContextParams.NOutputsMaxPerSeq)).Should().Be(24);
        Offset<LlamaContextParams>(nameof(LlamaContextParams.NThreads)).Should().Be(28);
        Offset<LlamaContextParams>(nameof(LlamaContextParams.YarnOrigCtx)).Should().Be(80);
        Offset<LlamaContextParams>(nameof(LlamaContextParams.CbEval)).Should().Be(88);
        Offset<LlamaContextParams>(nameof(LlamaContextParams.TypeK)).Should().Be(104);
        Offset<LlamaContextParams>(nameof(LlamaContextParams.MoeCacheSize)).Should().Be(112);
        Offset<LlamaContextParams>(nameof(LlamaContextParams.MoeCacheCpuShare)).Should().Be(120);
        Offset<LlamaContextParams>(nameof(LlamaContextParams.AbortCallback)).Should().Be(128);
        Offset<LlamaContextParams>(nameof(LlamaContextParams.Embeddings)).Should().Be(144);
        Offset<LlamaContextParams>(nameof(LlamaContextParams.KvUnified)).Should().Be(149);
        Offset<LlamaContextParams>(nameof(LlamaContextParams.Samplers)).Should().Be(152);
        Offset<LlamaContextParams>(nameof(LlamaContextParams.CtxOther)).Should().Be(168);

        Offset<LlamaModelQuantizeParams>(nameof(LlamaModelQuantizeParams.PruneLayers)).Should().Be(48);
        Offset<LlamaModelQuantizeParams>(nameof(LlamaModelQuantizeParams.MaxBufSize)).Should().Be(56);
        Offset<LlamaModelQuantizeParams>(nameof(LlamaModelQuantizeParams.StatsSchema)).Should().Be(80);
        Offset<LlamaModelQuantizeParams>(nameof(LlamaModelQuantizeParams.TargetBpw)).Should().Be(88);
        Offset<LlamaModelQuantizeParams>(nameof(LlamaModelQuantizeParams.TargetSize)).Should().Be(96);
        Offset<LlamaModelQuantizeParams>(nameof(LlamaModelQuantizeParams.TargetExclude)).Should().Be(112);
        Offset<LlamaModelQuantizeParams>(nameof(LlamaModelQuantizeParams.AbortCallbackData)).Should().Be(128);

        Offset<LlamaSamplerInterface>(nameof(LlamaSamplerInterface.BackendSetInput)).Should().Be(72);
        Offset<LlamaSamplerInterface>(nameof(LlamaSamplerInterface.BackendReset)).Should().Be(80);
        Offset<LlamaSamplerInterface>(nameof(LlamaSamplerInterface.CopyState)).Should().Be(88);

        Offset<LlamaPerfContextData>(nameof(LlamaPerfContextData.NReallocsSame)).Should().Be(44);
        Offset<LlamaPerfContextData>(nameof(LlamaPerfContextData.NReallocsDiff)).Should().Be(48);

        Offset<GgmlBackendDevProps>(nameof(GgmlBackendDevProps.Caps)).Should().Be(48);
    }

    /// <summary>The model defaults are the ones llama_model_default_params writes.</summary>
    [Fact]
    public unsafe void ModelParams_are_the_headers_defaults()
    {
        //Act
        LlamaModelParams defaults = NativeDefaults.ModelParams;

        //Assert
        ((IntPtr)defaults.Devices).Should().Be(IntPtr.Zero);
        ((IntPtr)defaults.TensorBuftOverrides).Should().Be(IntPtr.Zero);
        defaults.NGpuLayers.Should().Be(-1);
        defaults.SplitMode.Should().Be(LlamaSplitMode.Layer);
        defaults.LoadMode.Should().Be(LlamaLoadMode.Auto);
        defaults.LazyMode.Should().Be(LlamaLazyMode.Auto);
        defaults.MainGpu.Should().Be(0);
        ((IntPtr)defaults.TensorSplit).Should().Be(IntPtr.Zero);
        ((IntPtr)defaults.ProgressCallback).Should().Be(IntPtr.Zero);
        ((IntPtr)defaults.ProgressCallbackUserData).Should().Be(IntPtr.Zero);
        ((IntPtr)defaults.KvOverrides).Should().Be(IntPtr.Zero);
        defaults.VocabOnly.Should().Be((byte)0);
        defaults.CheckTensors.Should().Be((byte)0);
        defaults.UseExtraBufts.Should().Be((byte)1);
        defaults.NoHost.Should().Be((byte)0);
        defaults.NoAlloc.Should().Be((byte)0);
        defaults.LoadMtp.Should().Be((byte)0);
    }

    /// <summary>The context defaults are the ones llama_context_default_params writes.</summary>
    [Fact]
    public unsafe void ContextParams_are_the_headers_defaults()
    {
        //Act
        LlamaContextParams defaults = NativeDefaults.ContextParams;

        //Assert
        defaults.NCtx.Should().Be(512u);
        defaults.NBatch.Should().Be(2048u);
        defaults.NUbatch.Should().Be(512u);
        defaults.NSeqMax.Should().Be(1u);
        defaults.NRsSeq.Should().Be(0u);
        defaults.NOutputsMax.Should().Be(0u);
        defaults.NOutputsMaxPerSeq.Should().Be(1u);
        defaults.NThreads.Should().Be(4);
        defaults.NThreadsBatch.Should().Be(4);
        defaults.CtxType.Should().Be(LlamaContextType.Default);
        defaults.RopeScalingType.Should().Be(LlamaRopeScalingType.Unspecified);
        defaults.PoolingType.Should().Be(LlamaPoolingType.Unspecified);
        defaults.AttentionType.Should().Be(LlamaAttentionType.Unspecified);
        defaults.FlashAttnType.Should().Be(LlamaFlashAttnType.Auto);
        defaults.RopeFreqBase.Should().Be(0f);
        defaults.RopeFreqScale.Should().Be(0f);
        defaults.YarnExtFactor.Should().Be(-1f);
        defaults.YarnAttnFactor.Should().Be(-1f);
        defaults.YarnBetaFast.Should().Be(-1f);
        defaults.YarnBetaSlow.Should().Be(-1f);
        defaults.YarnOrigCtx.Should().Be(0u);
        ((IntPtr)defaults.CbEval).Should().Be(IntPtr.Zero);
        ((IntPtr)defaults.CbEvalUserData).Should().Be(IntPtr.Zero);
        defaults.TypeK.Should().Be(GgmlType.F16);
        defaults.TypeV.Should().Be(GgmlType.F16);
        defaults.MoeCacheSize.Should().Be((nuint)0);
        defaults.MoeCacheCpuShare.Should().Be(0f);
        ((IntPtr)defaults.AbortCallback).Should().Be(IntPtr.Zero);
        ((IntPtr)defaults.AbortCallbackData).Should().Be(IntPtr.Zero);
        defaults.Embeddings.Should().Be((byte)0);
        defaults.OffloadKqv.Should().Be((byte)1);
        defaults.NoPerf.Should().Be((byte)1);
        defaults.OpOffload.Should().Be((byte)1);
        defaults.SwaFull.Should().Be((byte)1);
        defaults.KvUnified.Should().Be((byte)0);
        ((IntPtr)defaults.Samplers).Should().Be(IntPtr.Zero);
        defaults.NSamplers.Should().Be((nuint)0);
        ((IntPtr)defaults.CtxOther).Should().Be(IntPtr.Zero);
    }

    /// <summary>The sampler chain defaults have the timers off, as the engine writes them.</summary>
    [Fact]
    public void SamplerChainParams_are_the_headers_defaults()
        => NativeDefaults.SamplerChainParams.NoPerf.Should().Be((byte)1);

    /// <summary>The quantization defaults come back with a sane thread count and file type.</summary>
    [Fact]
    public unsafe void QuantizeParams_are_the_headers_defaults()
    {
        //Act
        LlamaModelQuantizeParams defaults = NativeDefaults.QuantizeParams;

        //Assert
        defaults.NThread.Should().Be(0);
        defaults.Ftype.Should().Be(LlamaFtype.MostlyQ8_0);
        defaults.OutputTensorType.Should().Be(GgmlType.Count);
        defaults.TokenEmbeddingType.Should().Be(GgmlType.Count);
        defaults.QuantizeOutputTensor.Should().Be((byte)1);
        ((IntPtr)defaults.Imatrix).Should().Be(IntPtr.Zero);
        ((IntPtr)defaults.KvOverrides).Should().Be(IntPtr.Zero);
        ((IntPtr)defaults.TtOverrides).Should().Be(IntPtr.Zero);
        ((IntPtr)defaults.PruneLayers).Should().Be(IntPtr.Zero);
        ((ulong)defaults.MaxBufSize).Should().Be(8UL * 1024 * 1024 * 1024);
        ((IntPtr)defaults.Activations).Should().Be(IntPtr.Zero);
        ((IntPtr)defaults.Statistics).Should().Be(IntPtr.Zero);
        ((IntPtr)defaults.StatsSchema).Should().Be(IntPtr.Zero);
        defaults.TargetBpw.Should().Be(-1f);
        defaults.TargetSize.Should().Be(-1L);
        ((IntPtr)defaults.StateFile).Should().Be(IntPtr.Zero);
        ((IntPtr)defaults.TargetExclude).Should().Be(IntPtr.Zero);
        ((IntPtr)defaults.AbortCallback).Should().Be(IntPtr.Zero);
        ((IntPtr)defaults.AbortCallbackData).Should().Be(IntPtr.Zero);
    }

    private static int Offset<T>(string field) where T : struct => (int)Marshal.OffsetOf<T>(field);

    /// <summary>The capability queries answer without the engine having been asked to load anything.</summary>
    [Fact]
    public void Capability_queries_answer_on_this_platform()
    {
        //Arrange
        NativeLibraryLoader.EnsureLoaded();

        //Act
        bool mmap = NativeMethods.llama_supports_mmap();
        nuint maxDevices = NativeMethods.llama_max_devices();
        nuint maxSequences = NativeMethods.llama_max_parallel_sequences();

        //Assert
        mmap.Should().BeTrue();
        (maxDevices > 0).Should().BeTrue();
        (maxSequences > 0).Should().BeTrue();
    }
}
