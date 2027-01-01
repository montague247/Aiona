using System.Text.Json.Serialization;

namespace Aiona.Llm.Clients;

internal sealed record OllamaEmbedRequestPayload(
    [property: JsonPropertyName("model")] string Model,
    [property: JsonPropertyName("input")] string Input);
