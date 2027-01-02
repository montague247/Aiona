using System.Text.Json.Serialization;

namespace Aiona.Llm.Clients;

internal sealed record OllamaToolCallPayload(
    [property: JsonPropertyName("id")] string? Id = null,
    [property: JsonPropertyName("function")] OllamaToolCallFunctionPayload? Function = null);
