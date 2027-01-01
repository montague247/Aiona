using System.Text.Json.Serialization;

namespace Aiona.Workers.Contracts;

public sealed record WakewordWorkerWireMessage(
    [property: JsonPropertyName("type")] string Type,
    [property: JsonPropertyName("model_id")] string? ModelId = null,
    [property: JsonPropertyName("phrase")] string? Phrase = null,
    [property: JsonPropertyName("score")] double? Score = null,
    [property: JsonPropertyName("node_id")] string? NodeId = null,
    [property: JsonPropertyName("room")] string? Room = null,
    [property: JsonPropertyName("detected_at_utc")] DateTimeOffset? DetectedAtUtc = null,
    [property: JsonPropertyName("audio_archive_path")] string? AudioArchivePath = null,
    [property: JsonPropertyName("meta_archive_path")] string? MetadataArchivePath = null,
    [property: JsonPropertyName("speaker_id")] string? SpeakerId = null,
    [property: JsonPropertyName("speaker_name")] string? SpeakerName = null,
    [property: JsonPropertyName("speaker_confidence")] double? SpeakerConfidence = null,
    [property: JsonPropertyName("speaker_margin")] double? SpeakerMargin = null,
    [property: JsonPropertyName("speaker_verified")] bool? SpeakerVerified = null,
    [property: JsonPropertyName("message")] string? Message = null);
