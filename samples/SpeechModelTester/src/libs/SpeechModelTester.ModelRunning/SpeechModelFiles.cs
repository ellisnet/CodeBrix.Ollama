using System;
using System.Collections.Generic;

namespace SpeechModelTester.ModelRunning;

/// <summary>
/// Every file a speech model is loaded from, by part: the resolved paths the application hands the runner
/// once the model is in the store and its one-time setup is done.
/// </summary>
public sealed class SpeechModelFiles
{
    /// <summary>
    /// Records a model's files.
    /// </summary>
    /// <param name="modelName">The model's name, for example <c>maya1</c>.</param>
    /// <param name="components">Its parts, at most one per role.</param>
    /// <exception cref="ArgumentException">The name is blank, or two parts have the same role.</exception>
    /// <exception cref="ArgumentNullException">The parts, or one of them, is <see langword="null"/>.</exception>
    public SpeechModelFiles(string modelName, IReadOnlyList<SpeechModelComponent> components)
    {
        if (string.IsNullOrWhiteSpace(modelName))
        {
            throw new ArgumentException("A model name is required.", nameof(modelName));
        }
        ArgumentNullException.ThrowIfNull(components);

        var roles = new HashSet<string>(StringComparer.Ordinal);
        var copy = new List<SpeechModelComponent>(components.Count);
        foreach (SpeechModelComponent component in components)
        {
            ArgumentNullException.ThrowIfNull(component, nameof(components));
            if (!roles.Add(component.Role))
            {
                throw new ArgumentException(
                    modelName + " has two parts with the role '" + component.Role + "'.", nameof(components));
            }
            copy.Add(component);
        }

        ModelName = modelName;
        Components = copy.AsReadOnly();
    }

    /// <summary>Gets the model's name.</summary>
    public string ModelName { get; }

    /// <summary>Gets the model's parts.</summary>
    public IReadOnlyList<SpeechModelComponent> Components { get; }

    /// <summary>
    /// Finds the part that plays a role.
    /// </summary>
    /// <param name="role">One of the role names in <see cref="KnownSpeechModels"/>.</param>
    /// <returns>The part, or <see langword="null"/> when there is none in that role.</returns>
    public SpeechModelComponent FindComponent(string role)
    {
        foreach (SpeechModelComponent component in Components)
        {
            if (string.Equals(component.Role, role, StringComparison.Ordinal))
            {
                return component;
            }
        }

        return null;
    }

    /// <summary>
    /// Finds the part that plays a role, which must be there.
    /// </summary>
    /// <param name="role">One of the role names in <see cref="KnownSpeechModels"/>.</param>
    /// <returns>The part.</returns>
    /// <exception cref="SpeechRunningException">
    /// <see cref="SpeechRunningFailure.MissingFiles"/>: there is no part in that role.
    /// </exception>
    public SpeechModelComponent RequireComponent(string role)
    {
        return FindComponent(role) ?? throw new SpeechRunningException(
            ModelName + " was handed no " + role + " (it was handed: " + DescribeRoles() + ").",
            SpeechRunningFailure.MissingFiles);
    }

    /// <summary>
    /// The roles the model was handed, for a message.
    /// </summary>
    /// <returns>The roles, comma-separated, or "nothing".</returns>
    private string DescribeRoles()
    {
        if (Components.Count == 0)
        {
            return "nothing";
        }

        var roles = new List<string>(Components.Count);
        foreach (SpeechModelComponent component in Components)
        {
            roles.Add(component.Role);
        }
        return string.Join(", ", roles);
    }
}
