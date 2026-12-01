using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Net.Http;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using CodeBrix.Ollama.ModelManager;

namespace SpeechModelTester.ModelManagement;

/// <summary>
/// Makes sure every original repository a model needs is in the store at its pinned commit: it looks first,
/// and downloads what is missing only when that is allowed.
/// </summary>
/// <remarks>
/// <para>
/// Every repository is looked at BEFORE anything is downloaded, so that a run which is not allowed to
/// download names everything that is missing in one message, and a run which is allowed to knows the whole
/// of what it is about to fetch.
/// </para>
/// <para>
/// A repository is downloaded with the store's Hugging Face bundle pull at its pinned commit, after one
/// listing request that says how many files and bytes are coming and what licence the publisher states.
/// After the pull the store is looked at again, and the repository counts as acquired only when that look
/// finds every file at its stated size.
/// </para>
/// </remarks>
public sealed class ModelAcquirer
{
    private readonly IBundleStore _store;

    /// <summary>
    /// Creates an acquirer over a store.
    /// </summary>
    /// <param name="store">The store; the caller keeps ownership of it.</param>
    /// <exception cref="ArgumentNullException">The store is <see langword="null"/>.</exception>
    public ModelAcquirer(IBundleStore store)
    {
        ArgumentNullException.ThrowIfNull(store);
        _store = store;
    }

    /// <summary>
    /// Makes sure every repository a model needs is in the store.
    /// </summary>
    /// <param name="model">The model.</param>
    /// <param name="allowDownload">Whether a repository that is not in the store may be downloaded.</param>
    /// <param name="progress">
    /// Where to report, or <see langword="null"/> for nowhere. Reports are made on the calling thread, in
    /// order, as things happen.
    /// </param>
    /// <param name="cancellationToken">
    /// A token that cancels the work. What has arrived stays in the store, so a later run carries on.
    /// </param>
    /// <returns>The model, with the files of every repository.</returns>
    /// <exception cref="ModelManagementException">
    /// <see cref="ModelManagementFailure.ModelMissing"/> when something is missing and downloading is not
    /// allowed (the message names every missing repository); <see cref="ModelManagementFailure.DownloadFailed"/>
    /// when a download failed or left the store incomplete.
    /// </exception>
    /// <exception cref="OperationCanceledException">The work was cancelled.</exception>
    public async Task<AcquiredModel> AcquireAsync(
        SpeechModelDefinition model,
        bool allowDownload,
        IProgress<AcquireProgress> progress = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(model);

        var inspections = new List<StoredModelInspection>(model.Repositories.Count);
        var missing = new List<PinnedRepository>();
        foreach (PinnedRepository repository in model.Repositories)
        {
            cancellationToken.ThrowIfCancellationRequested();
            StoredModelInspection inspection = await _store
                .InspectAsync(repository.StoreName, repository.Revision, cancellationToken)
                .ConfigureAwait(false);
            inspections.Add(inspection);
            if (!inspection.IsPresent)
            {
                missing.Add(repository);
            }
        }

        if (missing.Count > 0 && !allowDownload)
        {
            throw new ModelManagementException(
                BuildMissingMessage(model, inspections),
                ModelManagementFailure.ModelMissing,
                missing.AsReadOnly(),
                null);
        }

        var acquired = new List<AcquiredRepository>(model.Repositories.Count);
        for (int index = 0; index < model.Repositories.Count; index++)
        {
            PinnedRepository repository = model.Repositories[index];
            StoredModelInspection inspection = inspections[index];

            if (inspection.IsPresent)
            {
                progress?.Report(AcquireProgress.AlreadyPresent(repository, inspection));
                ReportLicenceChange(repository, inspection.LicenseId, progress);
                acquired.Add(new AcquiredRepository(repository, inspection, false));
                continue;
            }

            StoredModelInspection downloaded = await DownloadAsync(repository, inspection, progress, cancellationToken)
                .ConfigureAwait(false);
            acquired.Add(new AcquiredRepository(repository, downloaded, true));
        }

        return new AcquiredModel(model, _store.StoreDirectory, acquired.AsReadOnly());
    }

    /// <summary>
    /// The message a refused download raises: every repository that is not in the store, why, and how
    /// much there is to fetch.
    /// </summary>
    /// <param name="model">The model.</param>
    /// <param name="inspections">What the store holds for each of its repositories, in the model's order.</param>
    /// <returns>The message, several lines long.</returns>
    internal static string BuildMissingMessage(
        SpeechModelDefinition model,
        IReadOnlyList<StoredModelInspection> inspections)
    {
        var message = new StringBuilder();
        message.Append(model.Name)
            .Append(" needs files that are not in the model store, and \"allowDownload\" is false. Missing:");

        long total = 0L;
        for (int index = 0; index < model.Repositories.Count; index++)
        {
            if (inspections[index].IsPresent)
            {
                continue;
            }

            PinnedRepository repository = model.Repositories[index];
            total += repository.ExpectedTotalBytes;
            message.AppendLine()
                .Append("  - ").Append(repository.Repository)
                .Append(" at commit ").Append(repository.Revision)
                .Append(" (").Append(repository.Description).Append(", ")
                .Append(repository.ExpectedFileCount.ToString(CultureInfo.InvariantCulture)).Append(" files, ")
                .Append(FormatBytes(repository.ExpectedTotalBytes)).Append(')')
                .AppendLine()
                .Append("    stored as ").Append(repository.StoreName).Append(' ').Append(inspections[index].Detail);
        }

        message.AppendLine()
            .Append("Set \"allowDownload\": true to download them (")
            .Append(FormatBytes(total))
            .Append(").");
        return message.ToString();
    }

    /// <summary>
    /// Downloads one repository and checks that the store then holds all of it.
    /// </summary>
    /// <param name="repository">The repository.</param>
    /// <param name="before">What the store held for it before.</param>
    /// <param name="progress">Where to report, or <see langword="null"/>.</param>
    /// <param name="cancellationToken">A token that cancels the download.</param>
    /// <returns>What the store holds afterwards, which is all of it.</returns>
    /// <exception cref="ModelManagementException">The download failed or left the store incomplete.</exception>
    private async Task<StoredModelInspection> DownloadAsync(
        PinnedRepository repository,
        StoredModelInspection before,
        IProgress<AcquireProgress> progress,
        CancellationToken cancellationToken)
    {
        progress?.Report(AcquireProgress.Listing(repository, before.Detail));

        try
        {
            RepositoryListing listing = await _store.ListAsync(repository, cancellationToken).ConfigureAwait(false);
            progress?.Report(AcquireProgress.Listed(listing));
            ReportLicenceChange(repository, listing.LicenseId, progress);

            var translator = new PullProgressTranslator(repository, listing.TotalBytes, listing.FileCount, progress);
            await foreach (PullProgress report in _store
                .PullAsync(repository, cancellationToken)
                .ConfigureAwait(false))
            {
                translator.Observe(report);
            }
            translator.Complete();
        }
        catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
        {
            throw;
        }
        catch (Exception exception) when (IsDownloadFailure(exception))
        {
            throw new ModelManagementException(
                repository.Repository + " at commit " + repository.Revision + " could not be downloaded: "
                    + exception.Message,
                ModelManagementFailure.DownloadFailed,
                new[] { repository },
                exception);
        }

        StoredModelInspection after = await _store
            .InspectAsync(repository.StoreName, repository.Revision, cancellationToken)
            .ConfigureAwait(false);
        if (!after.IsPresent)
        {
            throw new ModelManagementException(
                repository.Repository + " at commit " + repository.Revision
                    + " was downloaded, but " + after.StoreName + " " + after.Detail + ".",
                ModelManagementFailure.DownloadFailed,
                new[] { repository },
                null);
        }

        progress?.Report(new AcquireProgress(
            AcquireProgressKind.Downloaded,
            repository,
            null,
            0L,
            0L,
            after.TotalBytes,
            after.TotalBytes,
            after.Files.Count,
            after.LicenseId,
            after.LicenseSource,
            null));
        return after;
    }

    /// <summary>
    /// Says so when the licence the source states is not the one the pin recorded. The licence is reported
    /// and never enforced, so this is a notice and not a failure.
    /// </summary>
    /// <param name="repository">The pinned repository.</param>
    /// <param name="statedLicenseId">The licence identifier the source states now, or <see langword="null"/>.</param>
    /// <param name="progress">Where to report, or <see langword="null"/>.</param>
    private static void ReportLicenceChange(
        PinnedRepository repository,
        string statedLicenseId,
        IProgress<AcquireProgress> progress)
    {
        if (progress == null
            || string.Equals(statedLicenseId, repository.LicenseId, StringComparison.OrdinalIgnoreCase))
        {
            return;
        }

        progress.Report(AcquireProgress.Notice(
            repository,
            "the licence stated for " + repository.Repository + " is "
                + (statedLicenseId ?? "(none)") + ", but the catalogue recorded "
                + (repository.LicenseId ?? "(none)") + " when the commit was pinned; check the terms at "
                + repository.PageUrl));
    }

    /// <summary>
    /// Whether an exception is a download failing - the Hub, the network, a digest or the disk - as opposed
    /// to a mistake in the program.
    /// </summary>
    /// <param name="exception">The exception to classify.</param>
    /// <returns><see langword="true"/> when it is a download failure.</returns>
    private static bool IsDownloadFailure(Exception exception)
    {
        return exception is ModelManagerException
            || exception is HttpRequestException
            || exception is IOException
            || exception is UnauthorizedAccessException
            || exception is OperationCanceledException;
    }

    /// <summary>
    /// A size in bytes as a person reads it, with decimal units.
    /// </summary>
    /// <param name="bytes">The size.</param>
    /// <returns>For example "6.66 GB".</returns>
    internal static string FormatBytes(long bytes)
    {
        string[] units = { "bytes", "KB", "MB", "GB", "TB" };
        double value = bytes;
        int unit = 0;
        while (value >= 999.5d && unit < units.Length - 1)
        {
            value /= 1000d;
            unit++;
        }

        return unit == 0
            ? bytes.ToString("N0", CultureInfo.InvariantCulture) + " bytes"
            : value.ToString(value < 9.995d ? "0.00" : value < 99.95d ? "0.0" : "0", CultureInfo.InvariantCulture)
                + " " + units[unit];
    }
}
