using System;
using System.Collections.Generic;

namespace SpeechModelTester.ModelRunning;

/// <summary>
/// One part of a speech model as the runner receives it: what it is, and the files on disk. The runner
/// opens these paths as they are; it never looks anything up in a store.
/// </summary>
public sealed class SpeechModelComponent
{
    /// <summary>
    /// Describes one part.
    /// </summary>
    /// <param name="role">What it is, one of the role names in <see cref="KnownSpeechModels"/>.</param>
    /// <param name="name">What the store calls it, for messages.</param>
    /// <param name="format">The store's model format, for example "pytorch", "onnx" or "gguf", or <see langword="null"/>.</param>
    /// <param name="modelPath">The GGUF weights file of a GGUF model, or <see langword="null"/>.</param>
    /// <param name="files">
    /// The files of a bundle, from the publisher's relative path (forward slashes) to the absolute path on
    /// disk, or <see langword="null"/> for none. These are exactly the (name, path) pairs ModelRunner's ONNX
    /// load methods take.
    /// </param>
    /// <param name="projectorPaths">
    /// The projector files of a GGUF model, in the store's order - for Qwen3-TTS, the file that holds its code
    /// predictor and code2wav decoder - or <see langword="null"/> for none.
    /// </param>
    /// <exception cref="ArgumentException">The role or the name is blank, or the files repeat a name.</exception>
    public SpeechModelComponent(
        string role,
        string name,
        string format,
        string modelPath,
        IEnumerable<KeyValuePair<string, string>> files,
        IEnumerable<string> projectorPaths = null)
    {
        if (string.IsNullOrWhiteSpace(role))
        {
            throw new ArgumentException("A role is required.", nameof(role));
        }
        if (string.IsNullOrWhiteSpace(name))
        {
            throw new ArgumentException("A name is required.", nameof(name));
        }

        var copy = new Dictionary<string, string>(StringComparer.Ordinal);
        if (files != null)
        {
            foreach (KeyValuePair<string, string> file in files)
            {
                if (!copy.TryAdd(file.Key, file.Value))
                {
                    throw new ArgumentException(name + " lists the file " + file.Key + " twice.", nameof(files));
                }
            }
        }

        Role = role;
        Name = name;
        Format = format;
        ModelPath = modelPath;
        Files = copy;
        var projectors = new List<string>();
        if (projectorPaths != null)
        {
            foreach (string path in projectorPaths)
            {
                if (!string.IsNullOrWhiteSpace(path))
                {
                    projectors.Add(path);
                }
            }
        }
        ProjectorPaths = projectors.AsReadOnly();
    }

    /// <summary>Gets what the part is.</summary>
    public string Role { get; }

    /// <summary>Gets what the store calls it.</summary>
    public string Name { get; }

    /// <summary>Gets the store's model format, or <see langword="null"/>.</summary>
    public string Format { get; }

    /// <summary>Gets the GGUF weights file of a GGUF model, or <see langword="null"/>.</summary>
    public string ModelPath { get; }

    /// <summary>
    /// Gets the files of a bundle, from the publisher's relative path to the absolute path on disk. Empty,
    /// never <see langword="null"/>, for a GGUF model.
    /// </summary>
    public IReadOnlyDictionary<string, string> Files { get; }

    /// <summary>
    /// Gets the projector files of a GGUF model, in the store's order (ModelManager's
    /// <c>ResolvedModel.ProjectorPaths</c>). Empty, never <see langword="null"/>, when there are none.
    /// </summary>
    public IReadOnlyList<string> ProjectorPaths { get; }

    /// <summary>
    /// The path of one of the publisher's files.
    /// </summary>
    /// <param name="relativePath">The publisher's relative path, for example "config.json".</param>
    /// <returns>The absolute path on disk.</returns>
    /// <exception cref="SpeechRunningException">
    /// <see cref="SpeechRunningFailure.MissingFiles"/>: the part has no such file.
    /// </exception>
    public string RequireFile(string relativePath)
    {
        if (relativePath != null && Files.TryGetValue(relativePath, out string path))
        {
            return path;
        }

        throw new SpeechRunningException(
            Name + " has no file called " + relativePath + ".",
            SpeechRunningFailure.MissingFiles);
    }

    /// <summary>The role and the name, for a log line or a test failure.</summary>
    /// <returns>A one-line description.</returns>
    public override string ToString()
    {
        return Role + ": " + Name;
    }
}
