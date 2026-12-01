using System;
using System.Buffers.Binary;
using System.Security.Cryptography;

namespace CodeBrix.Ollama.ModelRunner;

/// <summary>
/// The seed a synthesis runs under: the one the request named, or a fresh one drawn for a request that named
/// none, so that the result can always report the seed that reproduces it.
/// </summary>
internal static class SpeechSeed
{
    /// <summary>The native engine's "draw a random seed" sentinel, which is never a seed here.</summary>
    internal const uint Reserved = uint.MaxValue;

    /// <summary>The seed to use.</summary>
    /// <param name="requested">The request's seed, or <see langword="null"/> for a fresh one.</param>
    /// <returns>A seed from 0 through 4294967294.</returns>
    internal static uint Resolve(uint? requested)
    {
        if (requested.HasValue) return requested.Value;

        Span<byte> bytes = stackalloc byte[4];
        uint seed;
        do
        {
            RandomNumberGenerator.Fill(bytes);
            seed = BinaryPrimitives.ReadUInt32LittleEndian(bytes);
        } while (seed == Reserved);

        return seed;
    }
}
