namespace SpeechModelTester.ModelManagement;

/// <summary>
/// Opens real workspaces: a CodeBrix.Ollama.ModelManager store in the folder named, with the setups the
/// application ships.
/// </summary>
public sealed class SpeechModelWorkspaceFactory : ISpeechModelWorkspaceFactory
{
    private readonly ModelSetupRegistry _setups;

    /// <summary>
    /// Creates a factory.
    /// </summary>
    /// <param name="setups">
    /// Which setup prepares which model, or <see langword="null"/> for <see cref="ModelSetupRegistry.CreateDefault"/>.
    /// </param>
    public SpeechModelWorkspaceFactory(ModelSetupRegistry setups = null)
    {
        _setups = setups ?? ModelSetupRegistry.CreateDefault();
    }

    /// <inheritdoc />
    public ISpeechModelWorkspace Open(string storeDirectory)
    {
        return new SpeechModelWorkspace(new ModelStoreBundleStore(storeDirectory), _setups);
    }
}
