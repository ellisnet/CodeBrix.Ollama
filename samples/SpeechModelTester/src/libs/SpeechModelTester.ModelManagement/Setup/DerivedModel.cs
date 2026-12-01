using System;
using CodeBrix.Ollama.ModelManager;

namespace SpeechModelTester.ModelManagement;

/// <summary>
/// One model the one-time setup writes into the store from an original repository - a GGUF conversion, an
/// ONNX export - named so that a later run can tell the work is already done.
/// </summary>
public sealed class DerivedModel
{
    /// <summary>
    /// Describes a derived model.
    /// </summary>
    /// <param name="role">What it is to the runner; one of the <see cref="ComponentRoles"/> values.</param>
    /// <param name="storeName">The name the setup stores it under.</param>
    /// <param name="sourceStoreName">The store name of the model it is made from.</param>
    /// <param name="description">A few words a person is shown, for example "Maya1 converted to GGUF".</param>
    /// <exception cref="ArgumentException">
    /// An argument is blank, or a name is not a valid, fully qualified model name.
    /// </exception>
    public DerivedModel(string role, string storeName, string sourceStoreName, string description)
    {
        if (string.IsNullOrWhiteSpace(role))
        {
            throw new ArgumentException("A role is required.", nameof(role));
        }
        if (string.IsNullOrWhiteSpace(description))
        {
            throw new ArgumentException("A description is required.", nameof(description));
        }
        CheckName(storeName, nameof(storeName));
        CheckName(sourceStoreName, nameof(sourceStoreName));

        Role = role;
        StoreName = storeName;
        SourceStoreName = sourceStoreName;
        Description = description;
    }

    /// <summary>Gets what the model is to the runner; one of the <see cref="ComponentRoles"/> values.</summary>
    public string Role { get; }

    /// <summary>Gets the name the setup stores it under.</summary>
    public string StoreName { get; }

    /// <summary>Gets the store name of the model it is made from.</summary>
    public string SourceStoreName { get; }

    /// <summary>Gets the few words a person is shown about it.</summary>
    public string Description { get; }

    /// <summary>The store name and the description, for a log line or a test failure.</summary>
    /// <returns>A one-line description.</returns>
    public override string ToString()
    {
        return StoreName + " (" + Description + ")";
    }

    /// <summary>
    /// Checks that a name is one the store accepts.
    /// </summary>
    /// <param name="name">The name.</param>
    /// <param name="parameterName">The parameter it was passed as.</param>
    /// <exception cref="ArgumentException">The name is blank or does not parse.</exception>
    private static void CheckName(string name, string parameterName)
    {
        if (string.IsNullOrWhiteSpace(name)
            || !ModelName.TryParse(name, out ModelName parsed)
            || !parsed.IsFullyQualified)
        {
            throw new ArgumentException(
                "'" + name + "' is not a valid, fully qualified model name.", parameterName);
        }
    }
}
