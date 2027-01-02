using System.Text.Json.Serialization;

namespace Aiona.Llm.Clients;

internal sealed record OllamaChatMessagePayload(
    [property: JsonPropertyName("role")] string Role,
    [property: JsonPropertyName("content")] string Content,
    [property: JsonPropertyName("thinking")] string? Thinking = null,
    [property: JsonPropertyName("tool_calls")] IReadOnlyList<OllamaToolCallPayload>? ToolCalls = null,
    [property: JsonPropertyName("tool_name")] string? ToolName = null,
    [property: JsonPropertyName("tool_call_id")] string? ToolCallId = null);
