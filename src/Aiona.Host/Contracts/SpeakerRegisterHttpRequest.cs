using System.Text.Json.Serialization;

namespace Aiona.Host;

public sealed record SpeakerRegisterHttpRequest(
    [property: JsonPropertyName("name")] string? Name = null,
    [property: JsonPropertyName("speakerId")] string? SpeakerId = null,
    [property: JsonPropertyName("language")] string? Language = null,
    [property: JsonPropertyName("audioFiles")] IReadOnlyList<string>? AudioFiles = null,
    [property: JsonPropertyName("captureLive")] bool CaptureLive = false,
    [property: JsonPropertyName("samples")] int? Samples = null);
