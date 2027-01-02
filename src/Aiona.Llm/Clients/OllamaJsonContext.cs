using System.Text.Json.Serialization;

namespace Aiona.Llm.Clients;

[JsonSourceGenerationOptions(DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull)]
[JsonSerializable(typeof(OllamaChatRequestPayload))]
[JsonSerializable(typeof(OllamaChatStreamLine))]
[JsonSerializable(typeof(OllamaEmbedRequestPayload))]
[JsonSerializable(typeof(OllamaEmbedResponsePayload))]
[JsonSerializable(typeof(OllamaTagsResponsePayload))]
internal sealed partial class OllamaJsonContext : JsonSerializerContext;
