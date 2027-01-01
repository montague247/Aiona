using Aiona.Core.Domain;

namespace Aiona.Memory.Abstractions;

public interface IEpisodicMemoryStore
{
    Task SaveAsync(EpisodicRecord record, CancellationToken cancellationToken = default);
    Task<IReadOnlyList<EpisodicRecord>> SearchAsync(
        string queryText,
        SpeakerIdentity speaker,
        int limit = 6,
        float[]? queryEmbedding = null,
        CancellationToken cancellationToken = default);
    Task<int> DeleteRecentAsync(string? speakerId, DateTimeOffset sinceUtc, CancellationToken cancellationToken = default);
}
