using System.Text.Json.Serialization;

namespace Aiona.Tools.Builtins;

/// <summary>Summary metadata for a single enrolled speaker read from <c>profiles.json</c>.</summary>
public sealed record RegisteredSpeakerProfileInfo(
    [property: JsonPropertyName("speaker_id")] string SpeakerId,
    [property: JsonPropertyName("name")] string Name,
    [property: JsonPropertyName("language")] string Language,
    [property: JsonPropertyName("sample_count")] int SampleCount,
    [property: JsonPropertyName("updated_at")] string? UpdatedAt = null);
