using System.Runtime.CompilerServices;
using Aiona.Llm.Abstractions;

namespace Aiona.Tests;

internal sealed class ScriptedToolCallingLlm : IAionaChatClient
{
    private readonly Queue<Func<LlmCompletionRequest, LlmCompletionResponse>> _handlers = new();

    public List<LlmCompletionRequest> RecordedRequests { get; } = [];

    public void Enqueue(Func<LlmCompletionRequest, LlmCompletionResponse> handler) => _handlers.Enqueue(handler);

    public Task<bool> IsReachableAsync(CancellationToken cancellationToken = default) => Task.FromResult(true);

    public Task<IReadOnlyList<string>> ListAvailableModelsAsync(CancellationToken cancellationToken = default) =>
        Task.FromResult<IReadOnlyList<string>>([]);

    public Task<LlmCompletionResponse> CompleteAsync(LlmCompletionRequest request, CancellationToken cancellationToken = default)
    {
        RecordedRequests.Add(request);
        var handler = _handlers.Dequeue();
        return Task.FromResult(handler(request));
    }

    public async IAsyncEnumerable<LlmStreamChunk> StreamAsync(
        LlmCompletionRequest request,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        var resp = await CompleteAsync(request, cancellationToken);
        if (!string.IsNullOrEmpty(resp.SpeakableText))
        {
            yield return new LlmStreamChunk(resp.SpeakableText, IsCompleted: false);
        }

        yield return new LlmStreamChunk(string.Empty, IsCompleted: true, resp);
    }
}
