namespace Aiona.Memory.Abstractions;

public interface IMemoryRetriever
{
    Task<MemoryRecallResult> RecallAsync(MemoryRecallQuery query, CancellationToken cancellationToken = default);
}
