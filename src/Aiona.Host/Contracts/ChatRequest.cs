using System.Text.Json.Serialization;

namespace Aiona.Host;

public sealed record ChatRequest(
    [property: JsonPropertyName("text")] string Text,
    [property: JsonPropertyName("language")] string? Language = null);
