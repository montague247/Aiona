using System.Text.Json.Serialization;

namespace Aiona.Llm.Clients;

internal sealed record OllamaTagModelPayload(
    [property: JsonPropertyName("name")] string Name);
