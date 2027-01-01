namespace Aiona.Llm.Abstractions;

public sealed record ChatMessageDto(
    string Role,
    string Content,
    string? ToolCallId = null);
