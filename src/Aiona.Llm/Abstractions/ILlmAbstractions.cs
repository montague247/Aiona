using Aiona.Core.Config;

namespace Aiona.Llm.Abstractions;

public sealed record ChatMessageDto(
    string Role,
    string Content,
    string? ToolCallId = null);

public sealed record ChatToolCall(
    string CallId,
    string ToolName,
    string ArgumentsJson);

public sealed record LlmCompletionRequest(
    string ModelId,
    string? SystemPrompt,
    IReadOnlyList<ChatMessageDto> Messages,
    double Temperature = 0.7,
    bool StripThinking = true,
    IReadOnlyList<string>? ToolNames = null);

public sealed record LlmCompletionResponse(
    string ModelId,
    string Content,
    string SpeakableText,
    string ThinkingText,
    IReadOnlyList<ChatToolCall> ToolCalls,
    long DurationMs);

public sealed record LlmStreamChunk(
    string DeltaText,
    bool IsCompleted,
    LlmCompletionResponse? FinalResponse = null);

public sealed record ModelRouteSelection(
    string LogicalRole,
    ModelSpec Model,
    ProviderSpec Provider);

public interface IAionaChatClient
{
    Task<LlmCompletionResponse> CompleteAsync(LlmCompletionRequest request, CancellationToken cancellationToken = default);
    IAsyncEnumerable<LlmStreamChunk> StreamAsync(LlmCompletionRequest request, CancellationToken cancellationToken = default);
    Task<bool> IsReachableAsync(CancellationToken cancellationToken = default);
}

public interface IAionaEmbeddingClient
{
    Task<float[]> EmbedAsync(string modelId, string text, CancellationToken cancellationToken = default);
}

public interface ILlmRouter
{
    ModelRouteSelection ResolveRoute(string logicalRole, bool includesPrivateMemory, bool allowCloudFallback);
}
