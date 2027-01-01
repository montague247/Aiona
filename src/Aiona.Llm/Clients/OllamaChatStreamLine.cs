using System.Text.Json.Serialization;

namespace Aiona.Llm.Clients;

internal sealed record OllamaChatStreamLine(
    [property: JsonPropertyName("model")] string? Model,
    [property: JsonPropertyName("message")] OllamaChatMessagePayload? Message,
    [property: JsonPropertyName("done")] bool Done);
