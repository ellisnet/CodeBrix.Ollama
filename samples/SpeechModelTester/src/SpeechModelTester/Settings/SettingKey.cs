namespace SpeechModelTester.Settings;

/// <summary>One key a settings file may hold: its exact spelling, whether it is required, and what it is.</summary>
internal sealed class SettingKey
{
    /// <summary>
    /// Describes one key.
    /// </summary>
    /// <param name="name">The exact, case-sensitive spelling.</param>
    /// <param name="isRequired">Whether a settings file must hold it.</param>
    /// <param name="description">What it is, for the help text.</param>
    public SettingKey(string name, bool isRequired, string description)
    {
        Name = name;
        IsRequired = isRequired;
        Description = description;
    }

    /// <summary>Gets the exact, case-sensitive spelling.</summary>
    public string Name { get; }

    /// <summary>Gets whether a settings file must hold it.</summary>
    public bool IsRequired { get; }

    /// <summary>Gets what it is, for the help text.</summary>
    public string Description { get; }
}
