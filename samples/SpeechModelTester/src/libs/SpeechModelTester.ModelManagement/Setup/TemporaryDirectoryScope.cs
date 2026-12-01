using System;
using System.Collections.Generic;
using System.IO;

namespace SpeechModelTester.ModelManagement;

/// <summary>
/// Points the process's temporary directory at another folder until it is disposed, and then puts back
/// exactly what was there - including "nothing was set".
/// </summary>
/// <remarks>
/// <para>
/// The store's conversions lay a checkpoint out under <see cref="Path.GetTempPath"/> before they read it,
/// hard-linked where the file system allows and copied where it does not. On macOS that directory is on the
/// boot drive, so a checkpoint kept on another volume would be COPIED there in full - gigabytes. Pointing it
/// at a folder on the store's own volume turns the copy into hard links and keeps the boot drive out of it.
/// </para>
/// <para>
/// .NET reads TMPDIR on Linux and macOS and TMP, then TEMP, on Windows every time it is asked, so setting
/// them in-process is enough. It is a PROCESS-WIDE change: this application runs one setup at a time and
/// nothing else, which is what makes it acceptable here.
/// </para>
/// </remarks>
internal sealed class TemporaryDirectoryScope : IDisposable
{
    private readonly List<KeyValuePair<string, string>> _previous = new List<KeyValuePair<string, string>>();
    private bool _disposed;

    /// <summary>
    /// Redirects the temporary directory.
    /// </summary>
    /// <param name="directory">The folder to use, which must exist.</param>
    private TemporaryDirectoryScope(string directory)
    {
        foreach (string variable in Variables)
        {
            _previous.Add(new KeyValuePair<string, string>(variable, Environment.GetEnvironmentVariable(variable)));
            Environment.SetEnvironmentVariable(variable, directory);
        }
    }

    /// <summary>Gets the environment variables .NET reads the temporary directory from on this platform.</summary>
    internal static IReadOnlyList<string> Variables
    {
        get { return OperatingSystem.IsWindows() ? new[] { "TMP", "TEMP" } : new[] { "TMPDIR" }; }
    }

    /// <summary>
    /// Points the temporary directory at a folder until the scope is disposed.
    /// </summary>
    /// <param name="directory">The folder, which must exist.</param>
    /// <returns>The scope; dispose it to put the previous values back.</returns>
    /// <exception cref="ArgumentException">The folder is blank.</exception>
    /// <exception cref="DirectoryNotFoundException">The folder does not exist.</exception>
    public static TemporaryDirectoryScope RedirectTo(string directory)
    {
        if (string.IsNullOrWhiteSpace(directory))
        {
            throw new ArgumentException("A folder is required.", nameof(directory));
        }
        if (!Directory.Exists(directory))
        {
            throw new DirectoryNotFoundException("The folder " + directory + " does not exist.");
        }

        return new TemporaryDirectoryScope(Path.GetFullPath(directory));
    }

    /// <summary>Puts back the values that were there before.</summary>
    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        foreach (KeyValuePair<string, string> previous in _previous)
        {
            Environment.SetEnvironmentVariable(previous.Key, previous.Value);
        }
    }
}
