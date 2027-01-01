using System.Text.Json.Serialization;

namespace Aiona.Llm.Clients;

internal sealed record OllamaEmbedResponsePayload(
    [property: JsonPropertyName("embeddings")] float[][]? Embeddings);
