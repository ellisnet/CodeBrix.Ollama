namespace SpeechModelTester.ModelManagement;

/// <summary>
/// Opens a workspace over a store folder. The folder comes from the settings file, so a workspace cannot
/// be made before the settings have been read; this is what the application holds instead.
/// </summary>
public interface ISpeechModelWorkspaceFactory
{
    /// <summary>
    /// Opens a workspace over a store folder, which need not exist yet.
    /// </summary>
    /// <param name="storeDirectory">The store folder.</param>
    /// <returns>The workspace; the caller disposes it.</returns>
    ISpeechModelWorkspace Open(string storeDirectory);
}
