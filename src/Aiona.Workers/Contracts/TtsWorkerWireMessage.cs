using System.Text.Json.Serialization;

namespace Aiona.Workers.Contracts;

/// <summary>JSON-Lines event emitted by <c>python -m tts --worker</c> on stdout.</summary>
public sealed record TtsWorkerWireMessage(
    [property: JsonPropertyName("type")] string? Type,
    [property: JsonPropertyName("turn_id")] string? TurnId = null,
    [property: JsonPropertyName("voice")] string? Voice = null,
    [property: JsonPropertyName("duration_sec")] double? DurationSec = null,
    [property: JsonPropertyName("completed")] bool? Completed = null,
    [property: JsonPropertyName("level")] double? Level = null,
    [property: JsonPropertyName("dbfs")] double? Dbfs = null,
    [property: JsonPropertyName("bands")] float[]? Bands = null,
    [property: JsonPropertyName("speaking")] bool? Speaking = null,
    [property: JsonPropertyName("message")] string? Message = null,
    [property: JsonPropertyName("audio_archive_path")] string? AudioArchivePath = null,
    [property: JsonPropertyName("meta_archive_path")] string? MetaArchivePath = null);
