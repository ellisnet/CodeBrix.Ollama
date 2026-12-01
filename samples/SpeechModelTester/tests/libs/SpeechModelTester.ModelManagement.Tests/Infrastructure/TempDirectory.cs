using System;
using System.IO;

namespace SpeechModelTester.ModelManagement.Tests;

/// <summary>
/// A folder of one test's own under the system temporary directory, deleted with everything in it when
/// the test is done. Nothing a test writes here is a model: the files are a few bytes each.
/// </summary>
internal sealed class TempDirectory : IDisposable
{
    /// <summary>Creates the folder.</summary>
    public TempDirectory()
    {
        Path = System.IO.Path.Combine(
            System.IO.Path.GetTempPath(),
            "SpeechModelTester.ModelManagement.Tests-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(Path);
    }

    /// <summary>Gets the absolute path of the folder.</summary>
    public string Path { get; }

    /// <summary>
    /// A path inside the folder, which this does not create.
    /// </summary>
    /// <param name="parts">The path's parts below the folder.</param>
    /// <returns>The absolute path.</returns>
    public string Combine(params string[] parts)
    {
        string path = Path;
        foreach (string part in parts)
        {
            path = System.IO.Path.Combine(path, part);
        }
        return path;
    }

    /// <summary>Deletes the folder and everything in it.</summary>
    public void Dispose()
    {
        try
        {
            if (Directory.Exists(Path))
            {
                Directory.Delete(Path, true);
            }
        }
        catch (IOException)
        {
            // A folder that cannot be deleted now is left for the system to clean up.
        }
        catch (UnauthorizedAccessException)
        {
            // Likewise.
        }
    }
}
