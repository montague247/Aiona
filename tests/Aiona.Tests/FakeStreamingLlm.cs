using System.Runtime.CompilerServices;
using Aiona.Llm.Abstractions;

namespace Aiona.Tests;

internal sealed class FakeStreamingLlm : IAionaChatClient
{
    public int CallCount { get; private set; }
    public string? LastUserMessage { get; private set; }

    public Task<bool> IsReachableAsync(CancellationToken cancellationToken = default) => Task.FromResult(true);

    public Task<IReadOnlyList<string>> ListAvailableModelsAsync(CancellationToken cancellationToken = default) =>
        Task.FromResult<IReadOnlyList<string>>([]);

    public Task<LlmCompletionResponse> CompleteAsync(LlmCompletionRequest request, CancellationToken cancellationToken = default)
    {
        CallCount++;
        LastUserMessage = request.Messages.LastOrDefault()?.Content;
        return Task.FromResult(new LlmCompletionResponse(request.ModelId, "It will be sunny.", "It will be sunny.", "", [], 10));
    }

    public async IAsyncEnumerable<LlmStreamChunk> StreamAsync(
        LlmCompletionRequest request,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        var r = await CompleteAsync(request, cancellationToken);
        yield return new LlmStreamChunk("It will ", false);
        yield return new LlmStreamChunk("be sunny.", false);
        yield return new LlmStreamChunk("", true, r);
    }
}
