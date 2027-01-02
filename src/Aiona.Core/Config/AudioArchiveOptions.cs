using System.Text.Json.Serialization;

namespace Aiona.Core.Config;

/// <summary>Configuration for the matched-audio archive (defaults active only in Development).</summary>
public sealed record AudioArchiveOptions(
    [property: JsonPropertyName("enabled")] bool? Enabled = null,
    [property: JsonPropertyName("archive_dir")] string ArchiveDirectory = "data/audio_archive",
    [property: JsonPropertyName("capture_wakeword_matches")] bool CaptureWakewordMatches = true,
    [property: JsonPropertyName("wakeword_pre_roll_seconds")] double WakewordPreRollSeconds = 2.0,
    [property: JsonPropertyName("max_retention_days")] int MaxRetentionDays = 30,
    [property: JsonPropertyName("capture_utterances")] bool CaptureUtterances = true,
    [property: JsonPropertyName("capture_tts")] bool CaptureTts = true)
{
    /// <summary>Returns true when archiving should run, defaulting to true in Development and false otherwise.</summary>
    public bool IsActive(bool isDevelopmentEnvironment) => Enabled ?? isDevelopmentEnvironment;
}
