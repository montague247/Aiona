using Aiona.Core.Domain;

namespace Aiona.Workers.Contracts;

public interface IContinuousVoiceWorker
{
    IAsyncEnumerable<VoiceListenerEvent> StreamVoiceEventsAsync(CancellationToken cancellationToken = default);
    Task SetListeningModeAsync(BrainMode mode, CancellationToken cancellationToken = default);
    Task SetTtsActiveAsync(bool active, CancellationToken cancellationToken = default);
}
