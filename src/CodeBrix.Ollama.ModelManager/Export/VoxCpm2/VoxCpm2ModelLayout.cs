using System.Collections.Generic;

namespace CodeBrix.Ollama.ModelManager; //was previously: src/voxcpm/model/voxcpm2.py@300e4260 (VoxCPM2Model.__init__), src/voxcpm/modules/minicpm4/model.py@300e4260, src/voxcpm/modules/locenc/local_encoder.py@300e4260, src/voxcpm/modules/locdit/local_dit_v2.py@300e4260;

/// <summary>
/// Every tensor a VoxCPM2 <c>model.safetensors</c> holds for a configuration - its name, as
/// <c>VoxCPM2Model.state_dict()</c> spells it, and its shape - in the order the modules are built.
/// </summary>
/// <remarks>
/// <para>
/// The checkpoint holds the four transformer stacks, the local encoder's input projection and class token, the
/// diffusion transformer's input, condition and output projections and its two time MLPs, the scalar quantizer,
/// the four projections between the parts and the stop predictor - 577 tensors for the published model. It holds
/// no <c>lm_head</c> (the text model never writes logits), no rotary cache (those buffers are not persistent) and
/// no audio VAE weight (those are in <c>audiovae.pth</c>). Every linear weight is <c>[out, in]</c>.
/// </para>
/// </remarks>
internal static class VoxCpm2ModelLayout
{
    /// <summary>The token embedding of the text-semantic model.</summary>
    internal const string EmbedTokens = "base_lm.embed_tokens.weight";

    /// <summary>The local encoder's class token.</summary>
    internal const string EncoderSpecialToken = "feat_encoder.special_token";

    /// <summary>The prefix of the local encoder's transformer.</summary>
    internal const string EncoderStack = "feat_encoder.encoder";

    /// <summary>The prefix of the local diffusion transformer.</summary>
    internal const string DitModule = "feat_decoder.estimator";

    /// <summary>The prefix of the local diffusion transformer's own transformer.</summary>
    internal const string DitStack = "feat_decoder.estimator.decoder";

    /// <summary>
    /// The expected tensors, in module order.
    /// </summary>
    /// <param name="config">The configuration.</param>
    /// <returns>The names and shapes.</returns>
    internal static IReadOnlyList<KeyValuePair<string, long[]>> Tensors(VoxCpm2Config config)
    {
        var list = new List<KeyValuePair<string, long[]>>();
        int hidden = config.BaseLm.HiddenSize;
        Add(list, EmbedTokens, config.VocabSize, hidden);
        AddStack(list, config.BaseLm);
        AddStack(list, config.ResidualLm);

        int encoder = config.LocalEncoder.HiddenSize;
        Add(list, EncoderSpecialToken, 1, 1, 1, encoder);
        AddLinear(list, "feat_encoder.in_proj", encoder, config.FeatureDim, true);
        AddStack(list, config.LocalEncoder);

        int dit = config.LocalDit.HiddenSize;
        AddLinear(list, DitModule + ".in_proj", dit, config.FeatureDim, true);
        AddLinear(list, DitModule + ".cond_proj", dit, config.FeatureDim, true);
        AddLinear(list, DitModule + ".out_proj", config.FeatureDim, dit, true);
        AddLinear(list, DitModule + ".time_mlp.linear_1", dit, dit, true);
        AddLinear(list, DitModule + ".time_mlp.linear_2", dit, dit, true);
        AddLinear(list, DitModule + ".delta_time_mlp.linear_1", dit, dit, true);
        AddLinear(list, DitModule + ".delta_time_mlp.linear_2", dit, dit, true);
        AddStack(list, config.LocalDit);

        AddLinear(list, "fsq_layer.in_proj", config.FsqLatentDim, hidden, true);
        AddLinear(list, "fsq_layer.out_proj", hidden, config.FsqLatentDim, true);
        AddLinear(list, "enc_to_lm_proj", hidden, encoder, true);
        AddLinear(list, "lm_to_dit_proj", dit, hidden, true);
        AddLinear(list, "res_to_dit_proj", dit, hidden, true);
        AddLinear(list, "fusion_concat_proj", hidden, hidden * 2, true);
        AddLinear(list, "stop_proj", hidden, hidden, true);
        AddLinear(list, "stop_head", 2, hidden, false);
        return list;
    }

    /// <summary>The nine tensors of one decoder layer, and the final normalization, of one stack.</summary>
    private static void AddStack(List<KeyValuePair<string, long[]>> list, VoxCpm2StackConfig stack)
    {
        for (int layer = 0; layer < stack.Layers; layer++)
        {
            string prefix = stack.LayerPrefix(layer);
            Add(list, prefix + ".input_layernorm.weight", stack.HiddenSize);
            Add(list, prefix + ".self_attn.q_proj.weight", stack.QueryWidth, stack.HiddenSize);
            Add(list, prefix + ".self_attn.k_proj.weight", stack.KeyValueWidth, stack.HiddenSize);
            Add(list, prefix + ".self_attn.v_proj.weight", stack.KeyValueWidth, stack.HiddenSize);
            Add(list, prefix + ".self_attn.o_proj.weight", stack.HiddenSize, stack.QueryWidth);
            Add(list, prefix + ".post_attention_layernorm.weight", stack.HiddenSize);
            Add(list, prefix + ".mlp.gate_proj.weight", stack.IntermediateSize, stack.HiddenSize);
            Add(list, prefix + ".mlp.up_proj.weight", stack.IntermediateSize, stack.HiddenSize);
            Add(list, prefix + ".mlp.down_proj.weight", stack.HiddenSize, stack.IntermediateSize);
        }

        Add(list, stack.NormName, stack.HiddenSize);
    }

    private static void AddLinear(List<KeyValuePair<string, long[]>> list, string module, int output, int input,
        bool bias)
    {
        Add(list, module + ".weight", output, input);
        if (bias)
        {
            Add(list, module + ".bias", output);
        }
    }

    private static void Add(List<KeyValuePair<string, long[]>> list, string name, params long[] shape)
    {
        list.Add(new KeyValuePair<string, long[]>(name, shape));
    }
}
