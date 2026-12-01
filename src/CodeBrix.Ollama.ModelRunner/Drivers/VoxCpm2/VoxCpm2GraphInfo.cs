using System.Collections.Generic;

namespace CodeBrix.Ollama.ModelRunner;

/// <summary>What <c>voxcpm2.json</c> says about one of the bundle's seven graphs.</summary>
internal sealed class VoxCpm2GraphInfo
{
    /// <summary>Creates the description.</summary>
    /// <param name="role">The graph's role, such as <c>base_lm</c>.</param>
    /// <param name="file">The bundle's name for the graph file.</param>
    /// <param name="data">The bundle's name for its weights side file, or <see langword="null"/> when it has none.</param>
    /// <param name="inputs">The inputs it declares: name against element type.</param>
    /// <param name="outputs">The outputs it declares: name against element type.</param>
    internal VoxCpm2GraphInfo(
        string role,
        string file,
        string data,
        IReadOnlyDictionary<string, OnnxElementType> inputs,
        IReadOnlyDictionary<string, OnnxElementType> outputs)
    {
        Role = role;
        File = file;
        Data = data;
        Inputs = inputs;
        Outputs = outputs;
    }

    /// <summary>The graph's role, such as <c>base_lm</c>.</summary>
    internal string Role { get; }

    /// <summary>The bundle's name for the graph file.</summary>
    internal string File { get; }

    /// <summary>The bundle's name for its weights side file, or <see langword="null"/> when it has none.</summary>
    internal string Data { get; }

    /// <summary>The inputs it declares: name against element type.</summary>
    internal IReadOnlyDictionary<string, OnnxElementType> Inputs { get; }

    /// <summary>The outputs it declares: name against element type.</summary>
    internal IReadOnlyDictionary<string, OnnxElementType> Outputs { get; }
}
