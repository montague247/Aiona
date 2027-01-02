using System.Text.Json.Serialization;

namespace Aiona.Llm.Clients;

internal sealed record OllamaToolDefinitionPayload(
    [property: JsonPropertyName("type")] string Type,
    [property: JsonPropertyName("function")] OllamaToolFunctionPayload Function);
