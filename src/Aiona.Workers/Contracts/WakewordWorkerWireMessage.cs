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
    [property: JsonPropertyName("message")] string? Message = null);
