using System.Text.Json.Serialization;

namespace Aiona.Llm.Clients;

internal sealed record OllamaChatMessagePayload(
    [property: JsonPropertyName("role")] string Role,
    [property: JsonPropertyName("content")] string Content);
