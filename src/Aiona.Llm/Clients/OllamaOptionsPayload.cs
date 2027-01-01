using System.Text.Json.Serialization;

namespace Aiona.Llm.Clients;

internal sealed record OllamaOptionsPayload(
    [property: JsonPropertyName("temperature")] double Temperature);
