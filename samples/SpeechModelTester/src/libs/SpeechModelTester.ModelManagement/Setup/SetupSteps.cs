using System;
using System.Globalization;
using CodeBrix.Ollama.ModelManager;

namespace SpeechModelTester.ModelManagement;

/// <summary>What the setup steps share: finding their source, their store, and whether to replace a broken copy.</summary>
internal static class SetupSteps
{
    /// <summary>
    /// The repository a step reads.
    /// </summary>
    /// <param name="model">The model.</param>
    /// <param name="role">The step's source role.</param>
    /// <returns>The repository.</returns>
    /// <exception cref="ArgumentException">The model has no repository in that role.</exception>
    public static PinnedRepository RequireSource(SpeechModelDefinition model, string role)
    {
        return model.FindRepository(role)
            ?? throw new ArgumentException(model.Name + " has no repository in the role '" + role + "'.", nameof(model));
    }

    /// <summary>
    /// The store a step converts or exports with.
    /// </summary>
    /// <param name="context">The setup's context.</param>
    /// <returns>The store.</returns>
    /// <exception cref="InvalidOperationException">The context carries no store.</exception>
    public static IModelStore RequireStore(ModelSetupContext context)
    {
        return context.Store
            ?? throw new InvalidOperationException("there is no model store to convert or export with");
    }

    /// <summary>
    /// Whether a step may replace what the store already holds under its output's name. A step runs only
    /// when its output is not present, so anything there is a broken copy - a file missing, a manifest that
    /// cannot be read - and replacing it is the repair. A name with nothing under it replaces nothing.
    /// </summary>
    /// <param name="context">The setup's context.</param>
    /// <param name="output">The step's output.</param>
    /// <returns><see langword="true"/> when the store holds something under the name that is not present.</returns>
    public static bool ReplacesBrokenCopy(ModelSetupContext context, DerivedModel output)
    {
        StoredModelInspection existing = context.FindExisting(output);
        return existing != null && existing.State != StoredModelState.Missing && !existing.IsPresent;
    }

    /// <summary>
    /// A size as a person reads it, in decimal units.
    /// </summary>
    /// <param name="bytes">The size.</param>
    /// <returns>For example "6.61 GB" or "52.6 MB".</returns>
    public static string DescribeBytes(long bytes)
    {
        if (bytes >= 1_000_000_000L)
        {
            return (bytes / 1e9).ToString("0.00", CultureInfo.InvariantCulture) + " GB";
        }
        if (bytes >= 1_000_000L)
        {
            return (bytes / 1e6).ToString("0.0", CultureInfo.InvariantCulture) + " MB";
        }

        return bytes.ToString("N0", CultureInfo.InvariantCulture) + " bytes";
    }
}
