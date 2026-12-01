using System;
using System.Collections.Generic;

namespace SpeechModelTester.ModelManagement;

/// <summary>
/// A model ready for the runner: its original repositories and every model the one-time setup derived from
/// them, each with its files on disk.
/// </summary>
public sealed class PreparedModel
{
    /// <summary>
    /// Records a prepared model.
    /// </summary>
    /// <param name="acquired">The model, every original repository of it in the store.</param>
    /// <param name="components">The originals first, in the model's order, then the derived models.</param>
    /// <param name="outcome">What the setup did on this run.</param>
    /// <exception cref="ArgumentNullException">An argument is <see langword="null"/>.</exception>
    public PreparedModel(AcquiredModel acquired, IReadOnlyList<PreparedComponent> components, SetupOutcome outcome)
    {
        ArgumentNullException.ThrowIfNull(acquired);
        ArgumentNullException.ThrowIfNull(components);

        Acquired = acquired;
        Components = new List<PreparedComponent>(components).AsReadOnly();
        Outcome = outcome;
    }

    /// <summary>Gets the model, every original repository of it in the store.</summary>
    public AcquiredModel Acquired { get; }

    /// <summary>Gets the model's definition.</summary>
    public SpeechModelDefinition Model
    {
        get { return Acquired.Model; }
    }

    /// <summary>Gets the originals first, in the model's order, then the derived models.</summary>
    public IReadOnlyList<PreparedComponent> Components { get; }

    /// <summary>Gets what the setup did on this run.</summary>
    public SetupOutcome Outcome { get; }

    /// <summary>
    /// Finds the part that plays a role.
    /// </summary>
    /// <param name="role">One of the <see cref="ComponentRoles"/> values.</param>
    /// <returns>The part, or <see langword="null"/> when the model has none in that role.</returns>
    public PreparedComponent FindComponent(string role)
    {
        foreach (PreparedComponent component in Components)
        {
            if (string.Equals(component.Role, role, StringComparison.Ordinal))
            {
                return component;
            }
        }

        return null;
    }
}
