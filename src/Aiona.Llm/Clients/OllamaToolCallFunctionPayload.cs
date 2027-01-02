using System.Text.Json;
using System.Text.Json.Serialization;

namespace Aiona.Llm.Clients;

internal sealed record OllamaToolCallFunctionPayload(
    [property: JsonPropertyName("index")] int? Index = null,
    [property: JsonPropertyName("name")] string? Name = null,
    [property: JsonPropertyName("arguments")] JsonElement Arguments = default);
