namespace SpeechModelTester.ModelManagement;

/// <summary>What the one-time setup did on this run.</summary>
public enum SetupOutcome
{
    /// <summary>The setup ran, and every derived model it planned is now in the store.</summary>
    Ran = 0,

    /// <summary>Every derived model the setup plans was already in the store, so it did not run.</summary>
    AlreadyDone = 1
}
