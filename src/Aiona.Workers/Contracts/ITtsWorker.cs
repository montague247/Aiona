using Aiona.Core.Domain;

namespace Aiona.Workers.Contracts;

public interface ITtsWorker
{
    Task SpeakAsync(TtsSpeakRequest request, Action<CoronaTelemetry>? onTelemetry = null, CancellationToken cancellationToken = default);
    Task StopAsync(CancellationToken cancellationToken = default);
}
