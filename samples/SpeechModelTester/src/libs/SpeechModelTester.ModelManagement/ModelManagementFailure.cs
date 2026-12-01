namespace SpeechModelTester.ModelManagement;

/// <summary>
/// What went wrong, in the few kinds an application acts differently on. Anything finer is in the message
/// and in the inner exception.
/// </summary>
public enum ModelManagementFailure
{
    /// <summary>Something else went wrong; read the message.</summary>
    Unknown = 0,

    /// <summary>
    /// The model needs files that are not in the store, and downloading was not allowed. The message names
    /// every one of them.
    /// </summary>
    ModelMissing = 1,

    /// <summary>
    /// Obtaining the files failed: the Hub could not be reached or refused the request, the bytes did not
    /// match what the publisher stated, or the disk refused them. Trying again may help.
    /// </summary>
    DownloadFailed = 2,

    /// <summary>The one-time setup for this model has not been written yet.</summary>
    SetupNotImplemented = 3,

    /// <summary>The one-time setup ran and failed.</summary>
    SetupFailed = 4
}
