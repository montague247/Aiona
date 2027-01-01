namespace Aiona.Llm.Abstractions;

public interface IAionaEmbeddingClient
{
    Task<float[]> EmbedAsync(string modelId, string text, CancellationToken cancellationToken = default);
}
