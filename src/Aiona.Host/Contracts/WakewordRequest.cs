using System.Text.Json.Serialization;

namespace Aiona.Host;

public sealed record WakewordRequest(
    [property: JsonPropertyName("phrase")] string? Phrase = null,
    [property: JsonPropertyName("modelId")] string? ModelId = null,
    [property: JsonPropertyName("score")] double Score = 1.0,
    [property: JsonPropertyName("trailingUtterance")] string? TrailingUtterance = null,
    [property: JsonPropertyName("nodeId")] string? NodeId = null,
    [property: JsonPropertyName("room")] string? Room = null,
    [property: JsonPropertyName("speakerId")] string? SpeakerId = null,
    [property: JsonPropertyName("speakerName")] string? SpeakerName = null,
    [property: JsonPropertyName("speakerConfidence")] double? SpeakerConfidence = null,
    [property: JsonPropertyName("speakerMargin")] double? SpeakerMargin = null,
    [property: JsonPropertyName("speakerVerified")] bool? SpeakerVerified = null);
