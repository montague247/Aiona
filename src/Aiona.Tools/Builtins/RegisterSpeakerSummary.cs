using System.Text.Json.Serialization;

namespace Aiona.Tools.Builtins;

public sealed record RegisterSpeakerSummary(
    [property: JsonPropertyName("status")] string Status,
    [property: JsonPropertyName("speaker_id")] string SpeakerId,
    [property: JsonPropertyName("name")] string? Name,
    [property: JsonPropertyName("language")] string Language,
    [property: JsonPropertyName("needs_name")] bool NeedsName,
    [property: JsonPropertyName("prompt_text")] string PromptText,
    [property: JsonPropertyName("calibration_phrases")] IReadOnlyList<string> CalibrationPhrases,
    [property: JsonPropertyName("sample_count")] int SampleCount = 0,
    [property: JsonPropertyName("profiles_path")] string? ProfilesPath = null,
    [property: JsonPropertyName("error")] string? Error = null);
