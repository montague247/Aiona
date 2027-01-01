namespace Aiona.Llm.Abstractions;

public sealed record LlmCompletionResponse(
    string ModelId,
    string Content,
    string SpeakableText,
    string ThinkingText,
    IReadOnlyList<ChatToolCall> ToolCalls,
    long DurationMs);
