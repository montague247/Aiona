using System.Text.Json.Serialization;

namespace Aiona.Llm.Clients;

internal sealed record OllamaTagsResponsePayload(
    [property: JsonPropertyName("models")] IReadOnlyList<OllamaTagModelPayload>? Models);
