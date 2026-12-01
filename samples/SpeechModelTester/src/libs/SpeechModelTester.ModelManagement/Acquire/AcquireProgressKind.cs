namespace SpeechModelTester.ModelManagement;

/// <summary>What an <see cref="AcquireProgress"/> report is about.</summary>
public enum AcquireProgressKind
{
    /// <summary>
    /// The repository is already in the store at its pinned commit, so nothing is requested. The report
    /// carries the file count, the size and the licence the store recorded.
    /// </summary>
    AlreadyPresent = 0,

    /// <summary>The repository is not in the store, or not all of it, and the Hub is being asked what it holds.</summary>
    Listing = 1,

    /// <summary>The Hub answered: the report carries the file count, the size and the licence it states.</summary>
    Listed = 2,

    /// <summary>Something a person should know that does not stop the run, in <see cref="AcquireProgress.Message"/>.</summary>
    Notice = 3,

    /// <summary>A file has started downloading (or been found already in the store).</summary>
    FileStarted = 4,

    /// <summary>More of the file in flight has arrived. These come several times a second.</summary>
    FileProgress = 5,

    /// <summary>The file in flight is complete.</summary>
    FileFinished = 6,

    /// <summary>
    /// Every file is there and the store is finishing the pull - checking the stored files, writing the
    /// manifest - in the words of <see cref="AcquireProgress.Message"/>.
    /// </summary>
    Finishing = 7,

    /// <summary>The repository has been downloaded and is in the store at its pinned commit.</summary>
    Downloaded = 8
}
