namespace SpeechModelTester.ModelManagement;

/// <summary>How much of one model a look at the store found.</summary>
public enum StoredModelState
{
    /// <summary>The store holds nothing under the model's name.</summary>
    Missing = 0,

    /// <summary>
    /// The store holds the model, at the expected revision when one was expected, and every file its
    /// manifest names is on disk at the size the manifest states.
    /// </summary>
    Present = 1,

    /// <summary>
    /// The store has a manifest under the model's name, but a file it names is missing or the wrong size,
    /// or the manifest could not be read. Pulling again repairs a missing file.
    /// </summary>
    Incomplete = 2,

    /// <summary>
    /// The store holds the model's name, but its record says it came from a different commit, or from no
    /// commit at all (an imported folder, for example).
    /// </summary>
    WrongRevision = 3
}
