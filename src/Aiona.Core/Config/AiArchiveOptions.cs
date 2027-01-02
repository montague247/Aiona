using System.Text.Json.Serialization;

namespace Aiona.Core.Config;

/// <summary>Configuration for the AI prompt, response, tool, and TTS metadata archive (defaults active only in Development).</summary>
public sealed record AiArchiveOptions(
    [property: JsonPropertyName("enabled")] bool? Enabled = null,
    [property: JsonPropertyName("archive_dir")] string ArchiveDirectory = "data/ai_archive",
    [property: JsonPropertyName("capture_turns")] bool CaptureTurns = true,
    [property: JsonPropertyName("capture_tts")] bool CaptureTts = true,
    [property: JsonPropertyName("include_system_prompt")] bool IncludeSystemPrompt = true,
    [property: JsonPropertyName("include_thinking")] bool IncludeThinking = true,
    [property: JsonPropertyName("max_retention_days")] int MaxRetentionDays = 30)
{
    /// <summary>Returns true when archiving should run, defaulting to true in Development and false otherwise.</summary>
    public bool IsActive(bool isDevelopmentEnvironment) => Enabled ?? isDevelopmentEnvironment;
}
