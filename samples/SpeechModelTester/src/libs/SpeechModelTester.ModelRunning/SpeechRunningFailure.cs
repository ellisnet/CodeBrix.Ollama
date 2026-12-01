namespace SpeechModelTester.ModelRunning;

/// <summary>
/// What went wrong, in the few kinds an application acts differently on. Anything finer is in the message
/// and in the inner exception.
/// </summary>
public enum SpeechRunningFailure
{
    /// <summary>Something else went wrong; read the message.</summary>
    Unknown = 0,

    /// <summary>Loading, generating or writing for this model has not been written yet.</summary>
    NotImplemented = 1,

    /// <summary>
    /// A value from the settings file cannot be used - an unknown generation override, a value out of
    /// range - which is the settings file's fault rather than the model's.
    /// </summary>
    InvalidSetting = 2,

    /// <summary>A file the runner needs was not among the files it was handed.</summary>
    MissingFiles = 3,

    /// <summary>The model could not be loaded.</summary>
    LoadFailed = 4,

    /// <summary>The model was loaded and generating speech failed.</summary>
    GenerationFailed = 5,

    /// <summary>The audio could not be written.</summary>
    WriteFailed = 6
}
