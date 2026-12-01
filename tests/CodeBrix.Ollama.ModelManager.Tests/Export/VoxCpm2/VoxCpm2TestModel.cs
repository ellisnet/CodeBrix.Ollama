using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.IO.Compression;
using System.Text;
using System.Text.Json;

namespace CodeBrix.Ollama.ModelManager.Tests;

/// <summary>
/// Synthetic VoxCPM2 models for the export tests: a configuration small enough to export in a moment, the tensor
/// inventories its two checkpoint files hold - written out here from the publisher's module tree, independently of
/// the exporter's own layout - deterministic values for every tensor, and writers for the two containers the
/// route reads: a bfloat16 safetensors file and a PyTorch zip pickle shaped like <c>audiovae.pth</c>, a top-level
/// dictionary with <c>metadata</c> and a <c>state_dict</c> that carries <c>weight_g</c>/<c>weight_v</c> pairs, an
/// <c>IntStorage</c> and <c>cuda:0</c> storages.
/// </summary>
/// <remarks>
/// It uses nothing but the base class library, so that a scratch program outside the repository can link it and
/// run the graphs it makes.
/// </remarks>
internal static class VoxCpm2TestModel
{
    /// <summary>
    /// The publisher's <c>config.json</c> of openbmb/VoxCPM2 at 7936080b41163874f38610f46f438e2c0757f9fd (sha256
    /// 405f0dcd92f7feba6011ed4eac5c8d4f74cba9712f07fd5cfa3063bbdd95402c), re-serialized compactly with the same
    /// values.
    /// </summary>
    internal const string PublishedConfigJson =
        "{\"architecture\": \"voxcpm2\", \"lm_config\": {\"bos_token_id\": 1, \"eos_token_id\": 2, \"hidden_size\": 2048," +
        " \"intermediate_size\": 6144, \"max_position_embeddings\": 32768, \"num_attention_heads\": 16, \"num_hidden" +
        "_layers\": 28, \"num_key_value_heads\": 2, \"rms_norm_eps\": 1e-05, \"rope_theta\": 10000, \"kv_channels\": 1" +
        "28, \"rope_scaling\": {\"type\": \"longrope\", \"long_factor\": [0.9977997200264581, 1.014658295992452, 1.03" +
        "49680404997148, 1.059429246056193, 1.0888815016813513, 1.1243301355211495, 1.166977103606075, 1.2182" +
        "568066927284, 1.2798772354275727, 1.3538666751582975, 1.4426259039919596, 1.5489853358570191, 1.6762" +
        "658237220625, 1.8283407612492941, 2.0096956085876183, 2.225478927469756, 2.481536379650452, 2.784415" +
        "934557119, 3.1413289096347365, 3.560047844772632, 4.048719380066383, 4.615569542115128, 5.2684819496" +
        "549835, 6.014438591970396, 6.858830049237097, 7.804668263503327, 8.851768731513417, 9.99600492938444" +
        ", 11.228766118181639, 12.536757560834843, 13.902257701387796, 15.303885189125953, 16.717837610115794" +
        ", 18.119465097853947, 19.484965238406907, 20.792956681060105, 22.02571786985731, 23.16995406772833, " +
        "24.217054535738416, 25.16289275000465, 26.007284207271347, 26.753240849586767, 27.40615325712662, 27" +
        ".973003419175363, 28.461674954469114, 28.880393889607006, 29.237306864684626, 29.540186419591297, 29" +
        ".79624387177199, 30.01202719065413, 30.193382037992453, 30.34545697551969, 30.47273746338473, 30.579" +
        "096895249787, 30.66785612408345, 30.741845563814174, 30.80346599254902, 30.85474569563567, 30.897392" +
        "663720595, 30.932841297560394, 30.962293553185553, 30.986754758742034, 31.007064503249293, 31.023923" +
        "07921529], \"short_factor\": [0.9977997200264581, 1.014658295992452, 1.0349680404997148, 1.05942924605" +
        "6193, 1.0888815016813513, 1.1243301355211495, 1.166977103606075, 1.2182568066927284, 1.2798772354275" +
        "727, 1.3538666751582975, 1.4426259039919596, 1.5489853358570191, 1.6762658237220625, 1.8283407612492" +
        "941, 2.0096956085876183, 2.225478927469756, 2.481536379650452, 2.784415934557119, 3.1413289096347365" +
        ", 3.560047844772632, 4.048719380066383, 4.615569542115128, 5.2684819496549835, 6.014438591970396, 6." +
        "858830049237097, 7.804668263503327, 8.851768731513417, 9.99600492938444, 11.228766118181639, 12.5367" +
        "57560834843, 13.902257701387796, 15.303885189125953, 16.717837610115794, 18.119465097853947, 19.4849" +
        "65238406907, 20.792956681060105, 22.02571786985731, 23.16995406772833, 24.217054535738416, 25.162892" +
        "75000465, 26.007284207271347, 26.753240849586767, 27.40615325712662, 27.973003419175363, 28.46167495" +
        "4469114, 28.880393889607006, 29.237306864684626, 29.540186419591297, 29.79624387177199, 30.012027190" +
        "65413, 30.193382037992453, 30.34545697551969, 30.47273746338473, 30.579096895249787, 30.667856124083" +
        "45, 30.741845563814174, 30.80346599254902, 30.85474569563567, 30.897392663720595, 30.932841297560394" +
        ", 30.962293553185553, 30.986754758742034, 31.007064503249293, 31.02392307921529], \"original_max_posi" +
        "tion_embeddings\": 32768}, \"vocab_size\": 73448, \"use_mup\": false, \"scale_emb\": 12, \"dim_model_base\": " +
        "256, \"scale_depth\": 1.4}, \"patch_size\": 4, \"feat_dim\": 64, \"scalar_quantization_latent_dim\": 512, \"s" +
        "calar_quantization_scale\": 9, \"residual_lm_num_layers\": 8, \"residual_lm_no_rope\": true, \"encoder_con" +
        "fig\": {\"hidden_dim\": 1024, \"ffn_dim\": 4096, \"num_heads\": 16, \"num_layers\": 12, \"kv_channels\": 128}, " +
        "\"dit_config\": {\"hidden_dim\": 1024, \"ffn_dim\": 4096, \"num_heads\": 16, \"num_layers\": 12, \"kv_channels\"" +
        ": 128, \"mean_mode\": false, \"cfm_config\": {\"sigma_min\": 1e-06, \"solver\": \"euler\", \"t_scheduler\": \"log" +
        "-norm\", \"inference_cfg_rate\": 2.0}}, \"audio_vae_config\": {\"encoder_dim\": 128, \"encoder_rates\": [2, 5" +
        ", 8, 8], \"latent_dim\": 64, \"decoder_dim\": 2048, \"decoder_rates\": [8, 6, 5, 2, 2, 2], \"sr_bin_boundar" +
        "ies\": [20000, 30000, 40000], \"sample_rate\": 16000, \"out_sample_rate\": 48000}, \"max_length\": 8192, \"d" +
        "evice\": \"cuda\", \"dtype\": \"bfloat16\"}";

    /// <summary>The tiny model's head width; its rotary embedding has half as many factors.</summary>
    internal const int HeadDim = 16;

    /// <summary>
    /// A tiny configuration of the same shape as the published one: two layers per stack, a language model 64 wide
    /// with four query and two key-value heads, a local encoder and diffusion transformer 32 wide with four heads of
    /// 16 (so their query width is twice their hidden width, as in the real model), a feed-forward width that is not
    /// a whole number of quantization blocks, a patch of two frames of eight, and an audio VAE that upsamples by six.
    /// </summary>
    internal static string TinyConfigJson(int patchSize = 2, int maxLength = 32, string extraLm = "",
        string extraRoot = "", string audioVae = null)
    {
        string factors = Factors(HeadDim / 2);
        return "{\n" +
            "  \"architecture\": \"voxcpm2\",\n" +
            "  \"lm_config\": {\"bos_token_id\": 1, \"eos_token_id\": 2, \"hidden_size\": 64, " +
            "\"intermediate_size\": 80, \"max_position_embeddings\": 64, \"num_attention_heads\": 4, " +
            "\"num_hidden_layers\": 2, \"num_key_value_heads\": 2, \"rms_norm_eps\": 1e-05, \"rope_theta\": 10000, " +
            "\"kv_channels\": 16, \"rope_scaling\": {\"type\": \"longrope\", \"long_factor\": " + factors +
            ", \"short_factor\": " + factors + ", \"original_max_position_embeddings\": 64}, \"vocab_size\": 40, " +
            "\"use_mup\": false, \"scale_emb\": 12, \"dim_model_base\": 256, \"scale_depth\": 1.4" + extraLm + "},\n" +
            "  \"patch_size\": " + patchSize.ToString(CultureInfo.InvariantCulture) + ",\n" +
            "  \"feat_dim\": 8,\n" +
            "  \"scalar_quantization_latent_dim\": 16,\n" +
            "  \"scalar_quantization_scale\": 9,\n" +
            "  \"residual_lm_num_layers\": 2,\n" +
            "  \"residual_lm_no_rope\": true,\n" +
            "  \"encoder_config\": {\"hidden_dim\": 32, \"ffn_dim\": 48, \"num_heads\": 4, \"num_layers\": 2, " +
            "\"kv_channels\": 16},\n" +
            "  \"dit_config\": {\"hidden_dim\": 32, \"ffn_dim\": 48, \"num_heads\": 4, \"num_layers\": 2, " +
            "\"kv_channels\": 16, \"mean_mode\": false, \"cfm_config\": {\"sigma_min\": 1e-06, \"solver\": \"euler\", " +
            "\"t_scheduler\": \"log-norm\", \"inference_cfg_rate\": 2.0}},\n" +
            "  \"audio_vae_config\": " + (audioVae ?? TinyAudioVaeJson()) + ",\n" +
            "  \"max_length\": " + maxLength.ToString(CultureInfo.InvariantCulture) + ",\n" +
            "  \"device\": \"cuda\",\n" +
            "  \"dtype\": \"bfloat16\"" + extraRoot + "\n" +
            "}\n";
    }

    /// <summary>The tiny audio VAE: latent 8, decoder 8 wide, strides 2 and 3, encoder 4 wide with strides 2 and 2.</summary>
    internal static string TinyAudioVaeJson(string decoderRates = "[2, 3]", int decoderDim = 8, string extra = "")
        => "{\"encoder_dim\": 4, \"encoder_rates\": [2, 2], \"latent_dim\": 8, \"decoder_dim\": " +
           decoderDim.ToString(CultureInfo.InvariantCulture) + ", \"decoder_rates\": " + decoderRates +
           ", \"sr_bin_boundaries\": [20000, 30000, 40000], \"sample_rate\": 16000, \"out_sample_rate\": 48000" +
           extra + "}";

    /// <summary>The shape of the tiny model, as the inventory writers need it.</summary>
    internal sealed class Shape
    {
        internal int Vocab = 40;
        internal int Hidden = 64;
        internal int Intermediate = 80;
        internal int Layers = 2;
        internal int ResidualLayers = 2;
        internal int Heads = 4;
        internal int KvHeads = 2;
        internal int Head = HeadDim;
        internal int Local = 32;
        internal int LocalFfn = 48;
        internal int LocalLayers = 2;
        internal int LocalHeads = 4;
        internal int Feat = 8;
        internal int Fsq = 16;
        internal int LatentDim = 8;
        internal int DecoderDim = 8;
        internal int[] DecoderRates = { 2, 3 };
        internal int EncoderDim = 4;
        internal int[] EncoderRates = { 2, 2 };
        internal int Buckets = 4;

        /// <summary>The published model's shape.</summary>
        internal static Shape Published() => new Shape
        {
            Vocab = 73448, Hidden = 2048, Intermediate = 6144, Layers = 28, ResidualLayers = 8, Heads = 16,
            KvHeads = 2, Head = 128, Local = 1024, LocalFfn = 4096, LocalLayers = 12, LocalHeads = 16, Feat = 64,
            Fsq = 512, LatentDim = 64, DecoderDim = 2048, DecoderRates = new[] { 8, 6, 5, 2, 2, 2 },
            EncoderDim = 128, EncoderRates = new[] { 2, 5, 8, 8 }, Buckets = 4
        };
    }

    /// <summary>
    /// The tensors of <c>model.safetensors</c>, in key order as the publisher's file lays them out (it sorts its
    /// keys), written from the module tree of <c>voxcpm2.py</c>.
    /// </summary>
    internal static List<KeyValuePair<string, long[]>> ModelInventory(Shape s = null)
    {
        s ??= new Shape();
        var list = new List<KeyValuePair<string, long[]>>();
        Add(list, "base_lm.embed_tokens.weight", s.Vocab, s.Hidden);
        AddStack(list, "base_lm", s.Layers, s.Hidden, s.Intermediate, s.Heads * s.Head, s.KvHeads * s.Head);
        AddStack(list, "residual_lm", s.ResidualLayers, s.Hidden, s.Intermediate, s.Heads * s.Head,
            s.KvHeads * s.Head);
        Add(list, "feat_encoder.special_token", 1, 1, 1, s.Local);
        Add(list, "feat_encoder.in_proj.weight", s.Local, s.Feat);
        Add(list, "feat_encoder.in_proj.bias", s.Local);
        AddStack(list, "feat_encoder.encoder", s.LocalLayers, s.Local, s.LocalFfn, s.LocalHeads * s.Head,
            s.KvHeads * s.Head);
        AddStack(list, "feat_decoder.estimator.decoder", s.LocalLayers, s.Local, s.LocalFfn, s.LocalHeads * s.Head,
            s.KvHeads * s.Head);
        foreach (string name in new[] { "in_proj", "cond_proj" })
        {
            Add(list, "feat_decoder.estimator." + name + ".weight", s.Local, s.Feat);
            Add(list, "feat_decoder.estimator." + name + ".bias", s.Local);
        }

        Add(list, "feat_decoder.estimator.out_proj.weight", s.Feat, s.Local);
        Add(list, "feat_decoder.estimator.out_proj.bias", s.Feat);
        foreach (string mlp in new[] { "time_mlp", "delta_time_mlp" })
        {
            foreach (string linear in new[] { "linear_1", "linear_2" })
            {
                Add(list, "feat_decoder.estimator." + mlp + "." + linear + ".weight", s.Local, s.Local);
                Add(list, "feat_decoder.estimator." + mlp + "." + linear + ".bias", s.Local);
            }
        }

        Add(list, "fsq_layer.in_proj.weight", s.Fsq, s.Hidden);
        Add(list, "fsq_layer.in_proj.bias", s.Fsq);
        Add(list, "fsq_layer.out_proj.weight", s.Hidden, s.Fsq);
        Add(list, "fsq_layer.out_proj.bias", s.Hidden);
        Add(list, "enc_to_lm_proj.weight", s.Hidden, s.Local);
        Add(list, "enc_to_lm_proj.bias", s.Hidden);
        Add(list, "lm_to_dit_proj.weight", s.Local, s.Hidden);
        Add(list, "lm_to_dit_proj.bias", s.Local);
        Add(list, "res_to_dit_proj.weight", s.Local, s.Hidden);
        Add(list, "res_to_dit_proj.bias", s.Local);
        Add(list, "fusion_concat_proj.weight", s.Hidden, 2 * s.Hidden);
        Add(list, "fusion_concat_proj.bias", s.Hidden);
        Add(list, "stop_proj.weight", s.Hidden, s.Hidden);
        Add(list, "stop_proj.bias", s.Hidden);
        Add(list, "stop_head.weight", 2, s.Hidden);
        list.Sort((left, right) => string.CompareOrdinal(left.Key, right.Key));
        return list;
    }

    /// <summary>
    /// The tensors of <c>audiovae.pth</c>'s state dictionary, in the order the publisher's file lists them: the
    /// encoder first, then the decoder - written from <c>audio_vae_v2.py</c>, with old-style weight norm.
    /// </summary>
    internal static List<KeyValuePair<string, long[]>> AudioVaeInventory(Shape s = null, bool includeEncoder = true)
    {
        s ??= new Shape();
        var list = new List<KeyValuePair<string, long[]>>();
        if (includeEncoder)
        {
            int width = s.EncoderDim;
            Conv(list, "encoder.block.0", width, 1, 7);
            for (int i = 0; i < s.EncoderRates.Length; i++)
            {
                string block = "encoder.block." + (i + 1).ToString(CultureInfo.InvariantCulture);
                for (int u = 0; u < 3; u++)
                {
                    Unit(list, block + ".block." + u.ToString(CultureInfo.InvariantCulture), width);
                }

                Add(list, block + ".block.3.alpha", 1, width, 1);
                Conv(list, block + ".block.4", width * 2, width, 2 * s.EncoderRates[i]);
                width *= 2;
            }

            Conv(list, "encoder.fc_mu", s.LatentDim, width, 3);
            Conv(list, "encoder.fc_logvar", s.LatentDim, width, 3);
        }

        Add(list, "decoder.sr_bin_boundaries", 3);
        Conv(list, "decoder.model.0", s.LatentDim, 1, 7);
        Conv(list, "decoder.model.1", s.DecoderDim, s.LatentDim, 1);
        int channels = s.DecoderDim;
        for (int i = 0; i < s.DecoderRates.Length; i++)
        {
            string block = "decoder.model." + (i + 2).ToString(CultureInfo.InvariantCulture);
            int output = channels / 2;
            Add(list, block + ".block.0.alpha", 1, channels, 1);
            Add(list, block + ".block.1.bias", output);
            Add(list, block + ".block.1.weight_g", channels, 1, 1);
            Add(list, block + ".block.1.weight_v", channels, output, 2 * s.DecoderRates[i]);
            for (int u = 2; u <= 4; u++)
            {
                Unit(list, block + ".block." + u.ToString(CultureInfo.InvariantCulture), output);
            }

            channels = output;
        }

        int last = s.DecoderRates.Length + 2;
        Add(list, "decoder.model." + last.ToString(CultureInfo.InvariantCulture) + ".alpha", 1, channels, 1);
        Conv(list, "decoder.model." + (last + 1).ToString(CultureInfo.InvariantCulture), 1, channels, 7);
        channels = s.DecoderDim;
        for (int i = 0; i < s.DecoderRates.Length; i++)
        {
            string module = "decoder.sr_cond_model." + (i + 2).ToString(CultureInfo.InvariantCulture);
            Add(list, module + ".scale_embed.weight", s.Buckets, channels);
            Add(list, module + ".bias_embed.weight", s.Buckets, channels);
            channels /= 2;
        }

        return list;
    }

    /// <summary>The boundaries <c>decoder.sr_bin_boundaries</c> holds.</summary>
    internal static readonly int[] Boundaries = { 20000, 30000, 40000 };

    /// <summary>
    /// Deterministic values for one tensor: a pseudo-random function of its name and position in [-1, 1], scaled -
    /// small for a weight, near one for a norm, positive for an <c>alpha</c>, a <c>weight_g</c> or a conditioning
    /// scale.
    /// </summary>
    internal static float[] Values(string name, long count)
    {
        double phase = 0;
        foreach (char character in name)
        {
            phase = (phase * 31 + character) % 1000;
        }

        var values = new float[count];
        bool norm = name.EndsWith("layernorm.weight", StringComparison.Ordinal)
            || name.EndsWith(".norm.weight", StringComparison.Ordinal);
        bool positive = name.EndsWith(".alpha", StringComparison.Ordinal)
            || name.EndsWith("weight_g", StringComparison.Ordinal)
            || name.EndsWith("scale_embed.weight", StringComparison.Ordinal);
        double amplitude = name.EndsWith(".bias", StringComparison.Ordinal) ? 0.05 : 0.25;
        for (long i = 0; i < count; i++)
        {
            //A hash of the position rather than a smooth wave, so that a weight matrix is of full rank like a trained
            //one and an 8-bit graph's error can be measured against its single-precision twin.
            double hash = Math.Sin((phase * 12.9898) + (i * 78.233)) * 43758.5453;
            double wave = (2 * (hash - Math.Floor(hash))) - 1;
            double value = norm ? 1 + (0.1 * wave)
                : positive ? 0.5 + (0.5 * Math.Abs(wave))
                : amplitude * wave;
            if (!norm && !positive && Math.Abs(value) < 0.001)
            {
                value = 0.001;
            }

            values[i] = (float)value;
        }

        return values;
    }

    /// <summary>A value rounded to bfloat16 the way PyTorch rounds it (to nearest, ties to even), as a float.</summary>
    internal static float Bf16(float value)
    {
        uint bits = BitConverter.SingleToUInt32Bits(value);
        uint rounding = 0x7FFFu + ((bits >> 16) & 1u);
        return BitConverter.UInt32BitsToSingle((bits + rounding) & 0xFFFF0000u);
    }

    /// <summary>The values a bfloat16 checkpoint of <see cref="Values"/> holds, widened back to floats.</summary>
    internal static float[] Bf16Values(string name, long count)
    {
        float[] values = Values(name, count);
        for (int i = 0; i < values.Length; i++)
        {
            values[i] = Bf16(values[i]);
        }

        return values;
    }

    /// <summary>Writes a bfloat16 safetensors file holding an inventory, with <see cref="Values"/> for every tensor.</summary>
    internal static void WriteSafetensors(string path, IReadOnlyList<KeyValuePair<string, long[]>> inventory,
        string dtype = "BF16")
    {
        using var data = new MemoryStream();
        using var header = new MemoryStream();
        using (var json = new Utf8JsonWriter(header))
        {
            json.WriteStartObject();
            foreach (KeyValuePair<string, long[]> entry in inventory)
            {
                long start = data.Length;
                float[] values = Values(entry.Key, Count(entry.Value));
                foreach (float value in values)
                {
                    if (dtype == "BF16")
                    {
                        ushort half = (ushort)(BitConverter.SingleToUInt32Bits(Bf16(value)) >> 16);
                        data.Write(BitConverter.GetBytes(half), 0, 2);
                    }
                    else
                    {
                        data.Write(BitConverter.GetBytes(value), 0, 4);
                    }
                }

                json.WriteStartObject(entry.Key);
                json.WriteString("dtype", dtype);
                json.WriteStartArray("shape");
                foreach (long dimension in entry.Value)
                {
                    json.WriteNumberValue(dimension);
                }

                json.WriteEndArray();
                json.WriteStartArray("data_offsets");
                json.WriteNumberValue(start);
                json.WriteNumberValue(data.Length);
                json.WriteEndArray();
                json.WriteEndObject();
            }

            json.WriteEndObject();
        }

        using var file = new FileStream(path, FileMode.Create, FileAccess.Write);
        file.Write(BitConverter.GetBytes((ulong)header.Length));
        header.WriteTo(file);
        data.WriteTo(file);
    }

    /// <summary>
    /// Writes a PyTorch zip checkpoint shaped like <c>audiovae.pth</c>: a protocol 2 pickle of
    /// <c>{"metadata": {"kwargs": {"sample_rate": 16000}}, "state_dict": OrderedDict(...)}</c>, the state dictionary
    /// carrying the <c>_metadata</c> attribute <c>torch.save</c> applies with BUILD, one storage per tensor on
    /// <c>cuda:0</c>, float storages for the weights and an <c>IntStorage</c> for the boundaries.
    /// </summary>
    internal static void WriteAudioVaePth(string path, IReadOnlyList<KeyValuePair<string, long[]>> inventory,
        bool nested = true)
    {
        var pickle = new PickleWriter();
        pickle.Protocol();
        if (nested)
        {
            pickle.EmptyDict().Mark();
            pickle.Unicode("metadata").EmptyDict().Unicode("kwargs").EmptyDict().Unicode("sample_rate").Int(16000)
                .SetItem().SetItem();
            pickle.Unicode("state_dict");
        }

        pickle.Global("collections", "OrderedDict").EmptyTuple().Reduce();
        pickle.Mark();
        for (int i = 0; i < inventory.Count; i++)
        {
            long[] shape = inventory[i].Value;
            long count = Count(shape);
            bool integer = inventory[i].Key.EndsWith("sr_bin_boundaries", StringComparison.Ordinal);
            pickle.Unicode(inventory[i].Key);
            pickle.Global("torch._utils", "_rebuild_tensor_v2");
            pickle.Mark();
            pickle.Mark().Unicode("storage").Global("torch", integer ? "IntStorage" : "FloatStorage")
                .Unicode(i.ToString(CultureInfo.InvariantCulture)).Unicode("cuda:0").Int(count).Tuple()
                .PersistentId();
            pickle.Int(0);
            pickle.Mark();
            foreach (long dimension in shape)
            {
                pickle.Int(dimension);
            }

            pickle.Tuple();
            pickle.Mark();
            long stride = 1;
            var strides = new long[shape.Length];
            for (int d = shape.Length - 1; d >= 0; d--)
            {
                strides[d] = stride;
                stride *= shape[d];
            }

            foreach (long value in strides)
            {
                pickle.Int(value);
            }

            pickle.Tuple();
            pickle.False();
            pickle.Global("collections", "OrderedDict").EmptyTuple().Reduce();
            pickle.Tuple().Reduce();
        }

        pickle.SetItems();
        pickle.EmptyDict().Unicode("_metadata").Global("collections", "OrderedDict").EmptyTuple().Reduce();
        pickle.Mark();
        pickle.Unicode(string.Empty).EmptyDict().Unicode("version").Int(1).SetItem();
        pickle.SetItems();
        pickle.SetItem();
        pickle.Build();
        if (nested)
        {
            pickle.SetItems();
        }

        byte[] bytes = pickle.Stop();
        using var archive = ZipFile.Open(path, ZipArchiveMode.Create);
        Store(archive, "vae/data.pkl", bytes);
        Store(archive, "vae/byteorder", Encoding.ASCII.GetBytes("little"));
        for (int i = 0; i < inventory.Count; i++)
        {
            using var data = new MemoryStream();
            if (inventory[i].Key.EndsWith("sr_bin_boundaries", StringComparison.Ordinal))
            {
                foreach (int boundary in Boundaries)
                {
                    data.Write(BitConverter.GetBytes(boundary), 0, 4);
                }
            }
            else
            {
                foreach (float value in Values(inventory[i].Key, Count(inventory[i].Value)))
                {
                    data.Write(BitConverter.GetBytes(value), 0, 4);
                }
            }

            Store(archive, "vae/data/" + i.ToString(CultureInfo.InvariantCulture), data.ToArray());
        }

        Store(archive, "vae/version", Encoding.ASCII.GetBytes("3\n"));
    }

    /// <summary>The three tokenizer files, small stand-ins whose bytes the export must copy unchanged.</summary>
    internal static readonly KeyValuePair<string, string>[] TokenizerFiles =
    {
        new KeyValuePair<string, string>("tokenizer.json",
            "{\"version\": \"1.0\", \"model\": {\"type\": \"BPE\", \"vocab\": {\"<unk>\": 0, \"<s>\": 1, \"</s>\": 2}}}\n"),
        new KeyValuePair<string, string>("tokenizer_config.json",
            "{\"tokenizer_class\": \"VoxCPM2Tokenizer\", \"add_bos_token\": true}\n"),
        new KeyValuePair<string, string>("special_tokens_map.json", "{\"bos_token\": \"<s>\", \"eos_token\": \"</s>\"}\n")
    };

    /// <summary>
    /// Writes a folder shaped like the publisher's repository: the configuration, both checkpoints, the tokenizer
    /// files, the publisher's tokenizer code and a README.
    /// </summary>
    internal static void WriteRepository(string root, string configJson = null, string modelDtype = "BF16")
    {
        Directory.CreateDirectory(root);
        File.WriteAllText(Path.Combine(root, "config.json"), configJson ?? TinyConfigJson());
        File.WriteAllText(Path.Combine(root, "README.md"), "# tiny voxcpm2\n");
        File.WriteAllText(Path.Combine(root, "tokenization_voxcpm2.py"), "raise RuntimeError('never run')\n");
        foreach (KeyValuePair<string, string> file in TokenizerFiles)
        {
            File.WriteAllText(Path.Combine(root, file.Key), file.Value);
        }

        WriteSafetensors(Path.Combine(root, "model.safetensors"), ModelInventory(), modelDtype);
        WriteAudioVaePth(Path.Combine(root, "audiovae.pth"), AudioVaeInventory());
    }

    /// <summary>The number of values a shape holds.</summary>
    internal static long Count(IReadOnlyList<long> shape)
    {
        long count = 1;
        foreach (long dimension in shape)
        {
            count *= dimension;
        }

        return count;
    }

    private static string Factors(int count)
    {
        var parts = new string[count];
        for (int i = 0; i < count; i++)
        {
            parts[i] = (1.0 + (0.5 * i)).ToString("R", CultureInfo.InvariantCulture);
        }

        return "[" + string.Join(", ", parts) + "]";
    }

    private static void AddStack(List<KeyValuePair<string, long[]>> list, string module, int layers, int hidden,
        int intermediate, int query, int keyValue)
    {
        for (int layer = 0; layer < layers; layer++)
        {
            string prefix = module + ".layers." + layer.ToString(CultureInfo.InvariantCulture);
            Add(list, prefix + ".input_layernorm.weight", hidden);
            Add(list, prefix + ".self_attn.q_proj.weight", query, hidden);
            Add(list, prefix + ".self_attn.k_proj.weight", keyValue, hidden);
            Add(list, prefix + ".self_attn.v_proj.weight", keyValue, hidden);
            Add(list, prefix + ".self_attn.o_proj.weight", hidden, query);
            Add(list, prefix + ".post_attention_layernorm.weight", hidden);
            Add(list, prefix + ".mlp.gate_proj.weight", intermediate, hidden);
            Add(list, prefix + ".mlp.up_proj.weight", intermediate, hidden);
            Add(list, prefix + ".mlp.down_proj.weight", hidden, intermediate);
        }

        Add(list, module + ".norm.weight", hidden);
    }

    private static void Conv(List<KeyValuePair<string, long[]>> list, string module, int output, int inputPerGroup,
        int kernel)
    {
        Add(list, module + ".bias", output);
        Add(list, module + ".weight_g", output, 1, 1);
        Add(list, module + ".weight_v", output, inputPerGroup, kernel);
    }

    private static void Unit(List<KeyValuePair<string, long[]>> list, string module, int channels)
    {
        Add(list, module + ".block.0.alpha", 1, channels, 1);
        Conv(list, module + ".block.1", channels, 1, 7);
        Add(list, module + ".block.2.alpha", 1, channels, 1);
        Conv(list, module + ".block.3", channels, channels, 1);
    }

    private static void Add(List<KeyValuePair<string, long[]>> list, string name, params long[] shape)
    {
        list.Add(new KeyValuePair<string, long[]>(name, shape));
    }

    private static void Store(ZipArchive archive, string name, byte[] bytes)
    {
        ZipArchiveEntry entry = archive.CreateEntry(name, CompressionLevel.NoCompression);
        using Stream stream = entry.Open();
        stream.Write(bytes, 0, bytes.Length);
    }

    /// <summary>The protocol 2 opcodes <c>audiovae.pth</c>'s pickle is written with, and nothing else.</summary>
    private sealed class PickleWriter
    {
        private readonly MemoryStream _stream = new MemoryStream();

        internal PickleWriter Protocol()
        {
            _stream.WriteByte(0x80);
            _stream.WriteByte(2);
            return this;
        }

        internal PickleWriter Mark() => Opcode((byte)'(');

        internal PickleWriter Tuple() => Opcode((byte)'t');

        internal PickleWriter EmptyTuple() => Opcode((byte)')');

        internal PickleWriter EmptyDict() => Opcode((byte)'}');

        internal PickleWriter Reduce() => Opcode((byte)'R');

        internal PickleWriter PersistentId() => Opcode((byte)'Q');

        internal PickleWriter SetItem() => Opcode((byte)'s');

        internal PickleWriter SetItems() => Opcode((byte)'u');

        internal PickleWriter Build() => Opcode((byte)'b');

        internal PickleWriter False() => Opcode(0x89);

        internal PickleWriter Unicode(string value)
        {
            byte[] bytes = Encoding.UTF8.GetBytes(value);
            _stream.WriteByte((byte)'X');
            _stream.Write(BitConverter.GetBytes(bytes.Length), 0, 4);
            _stream.Write(bytes, 0, bytes.Length);
            return this;
        }

        internal PickleWriter Int(long value)
        {
            _stream.WriteByte((byte)'J');
            _stream.Write(BitConverter.GetBytes(checked((int)value)), 0, 4);
            return this;
        }

        internal PickleWriter Global(string module, string name)
        {
            _stream.WriteByte((byte)'c');
            byte[] bytes = Encoding.UTF8.GetBytes(module + "\n" + name + "\n");
            _stream.Write(bytes, 0, bytes.Length);
            return this;
        }

        internal byte[] Stop()
        {
            _stream.WriteByte((byte)'.');
            return _stream.ToArray();
        }

        private PickleWriter Opcode(byte opcode)
        {
            _stream.WriteByte(opcode);
            return this;
        }
    }
}
