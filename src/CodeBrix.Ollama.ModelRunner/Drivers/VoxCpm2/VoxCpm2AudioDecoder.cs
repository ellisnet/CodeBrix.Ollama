using System;
using System.Collections.Generic;
using System.Threading;
using System.Threading.Tasks;

namespace CodeBrix.Ollama.ModelRunner; //was previously: OpenBMB/VoxCPM src/voxcpm/model/voxcpm2.py@300e426 (latent rearrangement L1128-1129, decode L979-987);

/// <summary>
/// VoxCPM2's patches into audio: the patches laid out as the audio VAE's latents and decoded at 48 kHz, in
/// overlapping chunks when the audio is long.
/// </summary>
/// <remarks>
/// <para>
/// THE LATENTS (<c>voxcpm2.py</c> L1128-1129). <c>rearrange(seq, "b t p d -> b d (t p)")</c>: channel <c>c</c> of
/// latent frame <c>4 * i + f</c> is value <c>[c][f]</c> of patch <c>i</c>. The decoder writes 1920 samples per
/// latent frame, in [-1, 1]; nothing is trimmed, gained or normalized, as the reference trims nothing in voice
/// design.
/// </para>
/// <para>
/// CHUNKS. The decoder is causal and sees at most <c>left_context_frames</c> (21) latent frames into the past, so
/// the frames <c>start .. end</c> decode exactly - to float rounding - as <c>start - 21 .. end</c> with the first
/// <c>21 * 1920</c> samples dropped; the bundle's export measured a chunk against a whole decode at 3.7e-8. Audio
/// longer than <see cref="DefaultChunkFrames"/> latent frames is decoded that way, which bounds the decoder's
/// working memory - about 60,000 floats per latent frame in its widest layers - at the cost of decoding the
/// context twice.
/// </para>
/// </remarks>
internal static class VoxCpm2AudioDecoder
{
    /// <summary>The latent frames decoded in one run: 200, eight seconds of audio.</summary>
    internal const int DefaultChunkFrames = 200;

    /// <summary>Lays patches out as the decoder's latents.</summary>
    /// <param name="patches">The patches, each channel-major <c>[feature][patchSize]</c>.</param>
    /// <param name="feature">Latent channels.</param>
    /// <param name="patchSize">Latent frames per patch.</param>
    /// <returns>The latents, <c>[feature][patches * patchSize]</c>.</returns>
    internal static float[] Latents(IReadOnlyList<float[]> patches, int feature, int patchSize)
    {
        int frames = patches.Count * patchSize;
        float[] latents = new float[(long)feature * frames];
        for (int i = 0; i < patches.Count; i++)
        {
            float[] patch = patches[i];
            for (int c = 0; c < feature; c++)
            {
                for (int f = 0; f < patchSize; f++) latents[(long)c * frames + i * patchSize + f] = patch[c * patchSize + f];
            }
        }

        return latents;
    }

    /// <summary>Decodes latents into audio, in chunks with left context when they are long.</summary>
    /// <param name="decoder">The audio VAE decoder graph.</param>
    /// <param name="latents">The latents, <c>[feature][frames]</c>.</param>
    /// <param name="feature">Latent channels.</param>
    /// <param name="frames">Latent frames.</param>
    /// <param name="samplesPerFrame">Samples the decoder writes per latent frame.</param>
    /// <param name="leftContext">Latent frames of history a chunk needs.</param>
    /// <param name="chunkFrames">The most latent frames one run decodes, not counting the context.</param>
    /// <param name="cancellationToken">A token to cancel the decode.</param>
    /// <returns>The samples, <c>frames * samplesPerFrame</c> of them.</returns>
    /// <exception cref="InferenceException">The decoder wrote something other than the samples it promises.</exception>
    internal static async Task<float[]> DecodeAsync(
        IOnnxModel decoder,
        float[] latents,
        int feature,
        int frames,
        int samplesPerFrame,
        int leftContext,
        int chunkFrames,
        CancellationToken cancellationToken)
    {
        if (chunkFrames < 1) throw new ArgumentOutOfRangeException(nameof(chunkFrames), chunkFrames, "A chunk is at least one frame.");

        float[] audio = new float[(long)frames * samplesPerFrame];
        for (int start = 0; start < frames; start += chunkFrames)
        {
            int end = Math.Min(start + chunkFrames, frames);
            int from = Math.Max(0, start - leftContext);
            int width = end - from;

            float[] slice;
            if (from == 0 && end == frames)
            {
                slice = latents;
            }
            else
            {
                slice = new float[(long)feature * width];
                for (int c = 0; c < feature; c++) Array.Copy(latents, (long)c * frames + from, slice, (long)c * width, width);
            }

            IReadOnlyDictionary<string, OnnxTensor> outputs = await decoder.RunAsync(
                new Dictionary<string, OnnxTensor>(StringComparer.Ordinal)
                {
                    ["latents"] = OnnxTensor.FromFloats(slice, 1, feature, width),
                },
                cancellationToken).ConfigureAwait(false);

            float[] written = VoxCpm2GraphNetwork.Require(
                outputs, "audio", (long)width * samplesPerFrame, VoxCpm2Bundle.AudioDecoderRole).Floats;
            long skip = (long)(start - from) * samplesPerFrame;
            Array.Copy(written, skip, audio, (long)start * samplesPerFrame, written.LongLength - skip);
        }

        return audio;
    }
}
