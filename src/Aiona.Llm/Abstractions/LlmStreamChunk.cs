namespace Aiona.Llm.Abstractions;

public sealed record LlmStreamChunk(
    string DeltaText,
    bool IsCompleted,
    LlmCompletionResponse? FinalResponse = null);
