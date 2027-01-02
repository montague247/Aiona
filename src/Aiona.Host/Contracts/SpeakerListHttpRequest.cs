using System.Text.Json.Serialization;

namespace Aiona.Host;

internal sealed record SpeakerListHttpRequest(
    [property: JsonPropertyName("language")] string? Language = null);
