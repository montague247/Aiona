using System.Text.Json.Serialization;

namespace Aiona.Llm.Clients;

internal sealed record OllamaChatRequestPayload(
    [property: JsonPropertyName("model")] string Model,
    [property: JsonPropertyName("messages")] IReadOnlyList<OllamaChatMessagePayload> Messages,
    [property: JsonPropertyName("stream")] bool Stream,
    [property: JsonPropertyName("options")] OllamaOptionsPayload Options,
    [property: JsonPropertyName("tools")] IReadOnlyList<OllamaToolDefinitionPayload>? Tools = null);
