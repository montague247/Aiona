using System.Runtime.CompilerServices;
using Aiona.Llm.Abstractions;

namespace Aiona.Console;

internal sealed class OfflineEchoChatClient : IAionaChatClient
{
    public Task<bool> IsReachableAsync(CancellationToken cancellationToken = default) => Task.FromResult(true);

    public Task<IReadOnlyList<string>> ListAvailableModelsAsync(CancellationToken cancellationToken = default) =>
        Task.FromResult<IReadOnlyList<string>>([]);

    public Task<LlmCompletionResponse> CompleteAsync(LlmCompletionRequest request, CancellationToken cancellationToken = default)
    {
        var last = request.Messages.LastOrDefault()?.Content ?? string.Empty;
        var msg = $"Offline Brain demo active: received '{last}'.";
        return Task.FromResult(new LlmCompletionResponse(request.ModelId, msg, msg, string.Empty, [], 5));
    }

    public async IAsyncEnumerable<LlmStreamChunk> StreamAsync(
        LlmCompletionRequest request,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        var resp = await CompleteAsync(request, cancellationToken);
        yield return new LlmStreamChunk(resp.SpeakableText, false);
        yield return new LlmStreamChunk(string.Empty, true, resp);
    }
}
