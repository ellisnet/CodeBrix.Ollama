using System;

namespace SpeechModelTester.ModelManagement;

/// <summary>
/// One file of a model in the store: the publisher's own relative path, the absolute path of the blob its
/// bytes live in, and its size.
/// </summary>
/// <remarks>
/// The blob path is what a runner opens. The store keeps files content addressed, so the file name on disk
/// says what the bytes are, not what the publisher called them; <see cref="Name"/> is the publisher's name.
/// </remarks>
public sealed class StoredFile
{
    /// <summary>
    /// Records one file.
    /// </summary>
    /// <param name="name">The publisher's relative path, with forward slashes.</param>
    /// <param name="path">The absolute path of the blob the bytes live in.</param>
    /// <param name="size">The size in bytes.</param>
    /// <exception cref="ArgumentException">The name or the path is blank.</exception>
    /// <exception cref="ArgumentOutOfRangeException">The size is negative.</exception>
    public StoredFile(string name, string path, long size)
    {
        if (string.IsNullOrWhiteSpace(name))
        {
            throw new ArgumentException("A file name is required.", nameof(name));
        }
        if (string.IsNullOrWhiteSpace(path))
        {
            throw new ArgumentException("A path is required.", nameof(path));
        }
        if (size < 0L)
        {
            throw new ArgumentOutOfRangeException(nameof(size), size, "A size cannot be negative.");
        }

        Name = name;
        Path = path;
        Size = size;
    }

    /// <summary>Gets the publisher's relative path, with forward slashes.</summary>
    public string Name { get; }

    /// <summary>Gets the absolute path of the blob the bytes live in.</summary>
    public string Path { get; }

    /// <summary>Gets the size in bytes.</summary>
    public long Size { get; }

    /// <summary>The name and the size, for a log line or a test failure.</summary>
    /// <returns>The name followed by the size in bytes.</returns>
    public override string ToString()
    {
        return Name + " (" + Size + " bytes)";
    }
}
