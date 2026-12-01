using System;
using System.Collections.Generic;
using System.Globalization;
using RunnerGenerationOptions = CodeBrix.Ollama.ModelRunner.SpeechGenerationOptions;

namespace SpeechModelTester.ModelRunning;

/// <summary>
/// The "generation" overrides of a settings file, by the names a settings file uses, and how each becomes a
/// member of ModelRunner's SpeechGenerationOptions. The names are the same for every model ModelRunner runs
/// through its ISpeechModel contract; a model that cannot honour one refuses it when it generates, and the
/// tester refuses it before anything is downloaded where it knows (VoxCPM2 takes only the two token limits).
/// </summary>
/// <remarks>
/// <para>
/// The ranges checked here are the ones SpeechGenerationOptions documents for every model: a temperature
/// finite and at least 0; top_p above 0 and at most 1; top_k at least 0 (0 keeps every token); a
/// repetition_penalty finite and above 0 (1 applies none); max_new_tokens at least 1; min_new_tokens at least
/// 0 and, when both are given, at most max_new_tokens. A model may refuse more - a minimum above its own
/// default maximum, say - and that refusal is a settings error too.
/// </para>
/// <para>
/// top_k, max_new_tokens and min_new_tokens are whole numbers; 40.0 is 40, and 40.5 is refused.
/// </para>
/// </remarks>
public static class SpeechGenerationOverrides
{
    /// <summary>Sampling temperature: lower is steadier, higher more varied.</summary>
    public const string Temperature = "temperature";

    /// <summary>Nucleus sampling: keep the smallest set of tokens whose probabilities add up to this.</summary>
    public const string TopP = "top_p";

    /// <summary>Keep only this many of the most likely tokens.</summary>
    public const string TopK = "top_k";

    /// <summary>The penalty on tokens already seen.</summary>
    public const string RepetitionPenalty = "repetition_penalty";

    /// <summary>The most tokens the model may generate: the longest audio one call can write.</summary>
    public const string MaxNewTokens = "max_new_tokens";

    /// <summary>How many tokens the model must generate before it may end the audio.</summary>
    public const string MinNewTokens = "min_new_tokens";

    private static readonly string[] AllNames =
    {
        Temperature, TopP, TopK, RepetitionPenalty, MaxNewTokens, MinNewTokens
    };

    /// <summary>Gets every override name a settings file may use, in the order the help lists them.</summary>
    public static IReadOnlyList<string> Names { get; } = Array.AsReadOnly(AllNames);

    /// <summary>
    /// Turns a settings file's overrides into ModelRunner's options, reporting every problem at once.
    /// </summary>
    /// <param name="modelName">The model, for the message.</param>
    /// <param name="overrides">The overrides by name; <see langword="null"/> or empty for none.</param>
    /// <returns>The options, or <see langword="null"/> when there are no overrides (the model's own settings).</returns>
    /// <exception cref="SpeechRunningException">
    /// <see cref="SpeechRunningFailure.InvalidSetting"/>: a name that is not an override, a fraction where a
    /// whole number goes, or a value outside its range.
    /// </exception>
    internal static RunnerGenerationOptions ToOptions(string modelName, IReadOnlyDictionary<string, double> overrides)
    {
        var problems = new List<string>();
        RunnerGenerationOptions options = Collect(modelName, overrides, problems);
        if (problems.Count > 0)
        {
            throw new SpeechRunningException(DescribeProblems(modelName, problems), SpeechRunningFailure.InvalidSetting);
        }

        return options;
    }

    /// <summary>
    /// The message for a list of override problems: the one problem as a sentence, or every problem after a
    /// heading that names the model.
    /// </summary>
    /// <param name="modelName">The model.</param>
    /// <param name="problems">The problems, each without a full stop; at least one.</param>
    /// <returns>The message.</returns>
    internal static string DescribeProblems(string modelName, IReadOnlyList<string> problems)
    {
        return problems.Count == 1
            ? problems[0] + "."
            : "the generation overrides are not valid for " + modelName + ": " + string.Join("; ", problems) + ".";
    }

    /// <summary>
    /// Turns a settings file's overrides into ModelRunner's options, adding every problem to a list rather
    /// than throwing, so that a caller can report them together with problems of its own.
    /// </summary>
    /// <param name="modelName">The model, for the message.</param>
    /// <param name="overrides">The overrides by name; <see langword="null"/> or empty for none.</param>
    /// <param name="problems">Where the problems go, each without a full stop.</param>
    /// <returns>
    /// The options (meaningful only when no problem was added), or <see langword="null"/> when there are no
    /// overrides.
    /// </returns>
    internal static RunnerGenerationOptions Collect(
        string modelName, IReadOnlyDictionary<string, double> overrides, List<string> problems)
    {
        if (overrides == null || overrides.Count == 0)
        {
            return null;
        }

        int before = problems.Count;
        var options = new RunnerGenerationOptions();
        foreach (KeyValuePair<string, double> entry in overrides)
        {
            string key = entry.Key;
            double value = entry.Value;
            string where = "'generation." + key + "'";
            switch (key)
            {
                case Temperature:
                    if (TryFloat(where, value, problems, out float temperature))
                    {
                        if (temperature < 0f)
                        {
                            problems.Add(where + " must be at least 0; " + Format(value) + " is not");
                        }
                        options.Temperature = temperature;
                    }
                    break;

                case TopP:
                    if (TryFloat(where, value, problems, out float topP))
                    {
                        if (topP <= 0f || topP > 1f)
                        {
                            problems.Add(where + " must be above 0 and at most 1; " + Format(value) + " is not");
                        }
                        options.TopP = topP;
                    }
                    break;

                case TopK:
                    if (TryWhole(where, value, problems, out int topK))
                    {
                        if (topK < 0)
                        {
                            problems.Add(where + " must be at least 0 (0 keeps every token); " + Format(value) + " is not");
                        }
                        options.TopK = topK;
                    }
                    break;

                case RepetitionPenalty:
                    if (TryFloat(where, value, problems, out float penalty))
                    {
                        if (penalty <= 0f)
                        {
                            problems.Add(where + " must be above 0 (1 applies none); " + Format(value) + " is not");
                        }
                        options.RepetitionPenalty = penalty;
                    }
                    break;

                case MaxNewTokens:
                    if (TryWhole(where, value, problems, out int maximum))
                    {
                        if (maximum < 1)
                        {
                            problems.Add(where + " must be at least 1; " + Format(value) + " is not");
                        }
                        options.MaxNewTokens = maximum;
                    }
                    break;

                case MinNewTokens:
                    if (TryWhole(where, value, problems, out int minimum))
                    {
                        if (minimum < 0)
                        {
                            problems.Add(where + " must be at least 0; " + Format(value) + " is not");
                        }
                        options.MinNewTokens = minimum;
                    }
                    break;

                default:
                    string suggestion = Suggest(key);
                    problems.Add(modelName + " does not take the generation override '" + key + "'"
                        + (suggestion == null ? string.Empty : " (did you mean '" + suggestion + "'?)")
                        + "; the overrides are " + string.Join(", ", AllNames));
                    break;
            }
        }

        if (problems.Count == before && options.MinNewTokens.HasValue && options.MaxNewTokens.HasValue
            && options.MinNewTokens.Value > options.MaxNewTokens.Value)
        {
            problems.Add("'generation." + MinNewTokens + "' (" + Format(options.MinNewTokens.Value)
                + ") must not be more than '" + "generation." + MaxNewTokens + "' (" + Format(options.MaxNewTokens.Value) + ")");
        }

        return options;
    }

    /// <summary>
    /// The settings-file name of the ModelRunner option an exception names, so that a refusal reads in the
    /// settings file's own words.
    /// </summary>
    /// <param name="parameterName">The parameter or property the exception names, which may be <see langword="null"/>.</param>
    /// <returns>The override's name, or <see langword="null"/> when it names none.</returns>
    internal static string FromOptionName(string parameterName)
    {
        switch (parameterName)
        {
            case nameof(RunnerGenerationOptions.Temperature):
                return Temperature;
            case nameof(RunnerGenerationOptions.TopP):
                return TopP;
            case nameof(RunnerGenerationOptions.TopK):
                return TopK;
            case nameof(RunnerGenerationOptions.RepetitionPenalty):
                return RepetitionPenalty;
            case nameof(RunnerGenerationOptions.MaxNewTokens):
                return MaxNewTokens;
            case nameof(RunnerGenerationOptions.MinNewTokens):
                return MinNewTokens;
            default:
                return null;
        }
    }

    /// <summary>
    /// The override a misspelt name probably meant: the same letters once case, hyphens, underscores and
    /// spaces are set aside ("topP", "Top-P" and "TOP_P" all mean "top_p").
    /// </summary>
    /// <param name="key">The name as written.</param>
    /// <returns>The override, or <see langword="null"/> when nothing is close.</returns>
    internal static string Suggest(string key)
    {
        string wanted = Squash(key);
        foreach (string name in AllNames)
        {
            if (string.Equals(Squash(name), wanted, StringComparison.Ordinal))
            {
                return name;
            }
        }

        return null;
    }

    private static string Squash(string value)
    {
        if (value == null)
        {
            return string.Empty;
        }

        var squashed = new System.Text.StringBuilder(value.Length);
        foreach (char character in value)
        {
            if (character != '_' && character != '-' && !char.IsWhiteSpace(character))
            {
                squashed.Append(char.ToLowerInvariant(character));
            }
        }
        return squashed.ToString();
    }

    private static bool TryFloat(string where, double value, List<string> problems, out float result)
    {
        result = (float)value;
        if (double.IsNaN(value) || double.IsInfinity(value) || float.IsInfinity(result))
        {
            problems.Add(where + " must be a finite number; " + Format(value) + " is not");
            return false;
        }
        return true;
    }

    private static bool TryWhole(string where, double value, List<string> problems, out int result)
    {
        result = 0;
        if (double.IsNaN(value) || double.IsInfinity(value) || Math.Floor(value) != value)
        {
            problems.Add(where + " must be a whole number; " + Format(value) + " is not");
            return false;
        }
        if (value < int.MinValue || value > int.MaxValue)
        {
            problems.Add(where + " is out of range: " + Format(value));
            return false;
        }

        result = (int)value;
        return true;
    }

    private static string Format(double value)
    {
        return value.ToString("R", CultureInfo.InvariantCulture);
    }
}
