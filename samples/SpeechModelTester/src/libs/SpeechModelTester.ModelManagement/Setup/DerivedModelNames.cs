using System;

namespace SpeechModelTester.ModelManagement;

/// <summary>
/// The names derived models are stored under. Each keeps the pinned commit of the repository it was made
/// from and adds what was done to it, so that a new pin never finds an old conversion and mistakes it for
/// its own.
/// </summary>
/// <remarks>
/// <c>hf.co/maya-research/maya1:&lt;commit&gt;</c> converted to GGUF is
/// <c>hf.co/maya-research/maya1:&lt;commit&gt;-gguf</c>, which is also the name
/// <c>ConvertToGgufAsync</c> chooses by itself for a source whose tag is the commit. An ONNX export's own
/// default would REPLACE the tag with "onnx" and so lose the commit, which is why a setup passes these
/// names as <c>OutputName</c> rather than relying on the defaults.
/// </remarks>
public static class DerivedModelNames
{
    /// <summary>What a GGUF conversion adds to the tag.</summary>
    public const string GgufSuffix = "gguf";

    /// <summary>What an ONNX export adds to the tag.</summary>
    public const string OnnxSuffix = "onnx";

    /// <summary>
    /// The name a model derived from a pinned repository is stored under.
    /// </summary>
    /// <param name="repository">The repository it is made from.</param>
    /// <param name="suffix">
    /// What was done, in lower-case letters, digits and hyphens, for example "gguf" or "onnx-int8".
    /// </param>
    /// <returns><c>hf.co/&lt;namespace&gt;/&lt;repository&gt;:&lt;commit&gt;-&lt;suffix&gt;</c>.</returns>
    /// <exception cref="ArgumentNullException">The repository is <see langword="null"/>.</exception>
    /// <exception cref="ArgumentException">The suffix is blank or holds another character.</exception>
    public static string For(PinnedRepository repository, string suffix)
    {
        ArgumentNullException.ThrowIfNull(repository);
        if (string.IsNullOrWhiteSpace(suffix))
        {
            throw new ArgumentException("A suffix is required.", nameof(suffix));
        }
        foreach (char character in suffix)
        {
            bool allowed = (character >= 'a' && character <= 'z')
                || (character >= '0' && character <= '9')
                || character == '-';
            if (!allowed)
            {
                throw new ArgumentException(
                    "A suffix is lower-case letters, digits and hyphens; '" + suffix + "' is not.",
                    nameof(suffix));
            }
        }

        return repository.StoreName + "-" + suffix;
    }

    /// <summary>
    /// The name a repository converted to GGUF is stored under.
    /// </summary>
    /// <param name="repository">The repository it is converted from.</param>
    /// <returns><c>hf.co/&lt;namespace&gt;/&lt;repository&gt;:&lt;commit&gt;-gguf</c>.</returns>
    public static string Gguf(PinnedRepository repository)
    {
        return For(repository, GgufSuffix);
    }

    /// <summary>
    /// The name a repository exported to ONNX is stored under.
    /// </summary>
    /// <param name="repository">The repository it is exported from.</param>
    /// <returns><c>hf.co/&lt;namespace&gt;/&lt;repository&gt;:&lt;commit&gt;-onnx</c>.</returns>
    public static string Onnx(PinnedRepository repository)
    {
        return For(repository, OnnxSuffix);
    }
}
