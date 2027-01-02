using System.Text.Json;
using System.Text.Json.Serialization;

namespace Aiona.Llm.Clients;

internal sealed record OllamaToolFunctionPayload(
    [property: JsonPropertyName("name")] string Name,
    [property: JsonPropertyName("description")] string Description,
    [property: JsonPropertyName("parameters")] JsonElement Parameters);
