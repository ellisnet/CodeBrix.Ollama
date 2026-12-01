using System;
using System.Reflection;
using CodeBrix.Ollama.ModelManager;

namespace SpeechModelTester.ModelManagement.Tests;

/// <summary>
/// Results of the store's conversions as the store itself would make them. <see cref="ConvertResult"/> has no
/// public constructor - only the store makes one - so a test builds it through its internal constructor by
/// reflection, the one place these tests reach past the public surface.
/// </summary>
internal static class StoreResults
{
    /// <summary>
    /// A conversion's result.
    /// </summary>
    /// <param name="name">The name it was stored under.</param>
    /// <param name="architecture">How the checkpoint was read.</param>
    /// <param name="tensorCount">The backbone's tensors.</param>
    /// <param name="outputBytes">The backbone's size.</param>
    /// <param name="typeWritten">The type the weights were written as.</param>
    /// <param name="projectorTensorCount">The projector's tensors, or 0 for none.</param>
    /// <param name="projectorBytes">The projector's size, or 0 for none.</param>
    /// <returns>The result.</returns>
    public static ConvertResult Convert(
        string name,
        CheckpointArchitecture architecture,
        int tensorCount,
        long outputBytes,
        GgufOutputType typeWritten,
        int projectorTensorCount = 0,
        long projectorBytes = 0L)
    {
        ConstructorInfo constructor = typeof(ConvertResult).GetConstructor(
            BindingFlags.Instance | BindingFlags.NonPublic,
            null,
            new[]
            {
                typeof(string), typeof(CheckpointArchitecture), typeof(int), typeof(long), typeof(long),
                typeof(GgufOutputType), typeof(string), typeof(string), typeof(int), typeof(long)
            },
            null) ?? throw new InvalidOperationException("ConvertResult's internal constructor has changed.");

        return (ConvertResult)constructor.Invoke(new object[]
        {
            name, architecture, tensorCount, outputBytes, outputBytes + projectorBytes, typeWritten,
            "CodeBrix.Ollama.ModelManager", "test", projectorTensorCount, projectorBytes
        });
    }
}
