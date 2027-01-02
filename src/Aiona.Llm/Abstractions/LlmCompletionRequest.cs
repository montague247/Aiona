namespace Aiona.Llm.Abstractions;

public sealed record LlmCompletionRequest(
    string ModelId,
    string? SystemPrompt,
    IReadOnlyList<ChatMessageDto> Messages,
    double Temperature = 0.7,
    bool StripThinking = true,
    IReadOnlyList<string>? ToolNames = null,
    IReadOnlyList<LlmToolDefinition>? Tools = null);
