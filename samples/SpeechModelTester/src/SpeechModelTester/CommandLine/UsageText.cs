using System.Collections.Generic;
using System.Globalization;
using System.Text;
using SpeechModelTester.ModelRunning;
using SpeechModelTester.Settings;

namespace SpeechModelTester.CommandLine;

/// <summary>The help text, written from the same tables the application checks against.</summary>
internal static class UsageText
{
    /// <summary>The one line that says how to get help, printed after a usage error.</summary>
    public const string HelpHint = "Run 'SpeechModelTester --help' for usage.";

    /// <summary>
    /// The whole help text.
    /// </summary>
    /// <returns>The text, each line ending in a newline.</returns>
    public static string Build()
    {
        var text = new StringBuilder();
        text.AppendLine("SpeechModelTester - generates speech with one text-to-speech model and writes a WAV file.");
        text.AppendLine();
        text.AppendLine("USAGE");
        text.AppendLine("  SpeechModelTester [--verbose] <path-to-settings.json>");
        text.AppendLine("  SpeechModelTester --help");
        text.AppendLine();
        text.AppendLine("  It reads the settings file, makes sure the model's original files are in the model");
        text.AppendLine("  store (downloading them when that is allowed), runs the model's one-time setup when");
        text.AppendLine("  it has not been done, generates the speech, writes the WAV file and prints a summary.");
        text.AppendLine();
        text.AppendLine("OPTIONS");
        text.AppendLine("  --help, -h      show this text and exit");
        text.AppendLine("  --verbose, -v   print the stack trace of an unexpected error");
        text.AppendLine();
        text.AppendLine("SETTINGS FILE");
        text.AppendLine("  One JSON object. Keys are case-sensitive and an unknown key is an error. Comments");
        text.AppendLine("  (// and /* */) and trailing commas are allowed. Relative paths resolve against the");
        text.AppendLine("  folder the settings file is in.");
        text.AppendLine();
        foreach (SettingKey key in SettingsReader.Keys)
        {
            text.Append("  ").Append(key.Name.PadRight(15))
                .Append(key.IsRequired ? "required  " : "optional  ")
                .AppendLine(key.Description);
        }
        text.AppendLine();
        text.AppendLine("  Example:");
        text.AppendLine("    {");
        text.AppendLine("      \"model\": \"maya1\",");
        text.AppendLine("      \"text\": \"Welcome to the test. <laugh> This is working!\",");
        text.AppendLine("      \"voice\": \"A warm, middle-aged female voice with a calm, clear delivery.\",");
        text.AppendLine("      \"allowDownload\": false,");
        text.AppendLine("      \"modelStore\": \"/Volumes/VideoWork/CodeBrix_Ollama_Models\",");
        text.AppendLine("      \"output\": \"output/maya1-test.wav\",");
        text.AppendLine("      \"seed\": 1234");
        text.AppendLine("    }");
        text.AppendLine();
        text.AppendLine("GENERATION OVERRIDES");
        text.AppendLine("  " + string.Join(", ", SpeechGenerationOverrides.Names) + ".");
        text.AppendLine("  top_k and the two token counts are whole numbers. Left out, the model's own published");
        text.AppendLine("  settings are used. They are checked before anything is downloaded, set up or loaded,");
        text.AppendLine("  and a name the model does not take, or a value out of range, ends the run with 2.");
        text.AppendLine("  " + KnownSpeechModels.VoxCpm2 + " takes only max_new_tokens and min_new_tokens, counted in 0.16 s patches:");
        text.AppendLine("  it samples no tokens, so the other four mean nothing to it and are refused.");
        text.AppendLine();
        text.AppendLine("LANGUAGE (" + KnownSpeechModels.Qwen3TtsVoiceDesign + " only)");
        text.AppendLine("  " + Qwen3TtsSynthesizerFactory.Languages.Describe() + ".");
        text.AppendLine("  Written as the code or the English name, in any case; \"en-US\" is read as \"en\". Left out,");
        text.AppendLine("  the model decides. Anything else ends the run with 2 before anything is downloaded.");
        text.AppendLine();
        text.AppendLine("EXIT CODES");
        foreach (KeyValuePair<int, string> code in ExitCodes.Descriptions)
        {
            text.Append("  ").Append(code.Key.ToString(CultureInfo.InvariantCulture).PadLeft(3))
                .Append("  ").AppendLine(code.Value);
        }
        return text.ToString();
    }
}
