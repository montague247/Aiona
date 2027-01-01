using Aiona.Core.Domain;

namespace Aiona.Memory.Abstractions;

public interface IMemoryConsolidator
{
    Task<int> ConsolidateSessionAsync(string sessionId, SpeakerIdentity speaker, CancellationToken cancellationToken = default);
}
