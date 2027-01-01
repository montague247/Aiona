namespace Aiona.Llm.Abstractions;

public sealed record ChatToolCall(
    string CallId,
    string ToolName,
    string ArgumentsJson);
