using System.Text.Json.Serialization;

namespace Aiona.Workers.Contracts;

public sealed record AudioArchiveRecord(
    [property: JsonPropertyName("event_id")] string EventId,
    [property: JsonPropertyName("kind")] string Kind,
    [property: JsonPropertyName("captured_at_utc")] DateTimeOffset CapturedAtUtc,
    [property: JsonPropertyName("model_id")] string ModelId,
    [property: JsonPropertyName("phrase")] string Phrase,
    [property: JsonPropertyName("score")] double Score,
    [property: JsonPropertyName("threshold")] double Threshold,
    [property: JsonPropertyName("debounce_seconds")] double DebounceSeconds,
    [property: JsonPropertyName("node_id")] string NodeId,
    [property: JsonPropertyName("room")] string Room,
    [property: JsonPropertyName("environment")] string Environment,
    [property: JsonPropertyName("source")] string Source,
    [property: JsonPropertyName("audio_file")] string? AudioFile = null,
    [property: JsonPropertyName("sample_rate")] int? SampleRate = null,
    [property: JsonPropertyName("channels")] int? Channels = null,
    [property: JsonPropertyName("sample_width_bytes")] int? SampleWidthBytes = null,
    [property: JsonPropertyName("num_samples")] int? NumSamples = null,
    [property: JsonPropertyName("duration_seconds")] double? DurationSeconds = null,
    [property: JsonPropertyName("rms_dbfs")] double? RmsDbfs = null,
    [property: JsonPropertyName("peak_dbfs")] double? PeakDbfs = null,
    [property: JsonPropertyName("speaker_id")] string? SpeakerId = null,
    [property: JsonPropertyName("transcript")] string? Transcript = null,
    [property: JsonPropertyName("language")] string? Language = null);
