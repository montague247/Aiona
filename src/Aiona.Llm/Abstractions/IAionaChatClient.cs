namespace Aiona.Llm.Abstractions;

public interface IAionaChatClient
{
    Task<LlmCompletionResponse> CompleteAsync(LlmCompletionRequest request, CancellationToken cancellationToken = default);
    IAsyncEnumerable<LlmStreamChunk> StreamAsync(LlmCompletionRequest request, CancellationToken cancellationToken = default);
    Task<bool> IsReachableAsync(CancellationToken cancellationToken = default);
    Task<IReadOnlyList<string>> ListAvailableModelsAsync(CancellationToken cancellationToken = default);
}
