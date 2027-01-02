using Aiona.Core.Domain;
using Aiona.Workers.Contracts;

namespace Aiona.Tests;

internal sealed class RecordingTtsWorker : ITtsWorker
{
    public List<TtsSpeakRequest> SpokenRequests { get; } = [];

    public Task SpeakAsync(
        TtsSpeakRequest request,
        Action<CoronaTelemetry>? onTelemetry = null,
        CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        SpokenRequests.Add(request);
        onTelemetry?.Invoke(new CoronaTelemetry(0.4, -20.0, new float[24], Speaking: true));
        onTelemetry?.Invoke(new CoronaTelemetry(0.0, -120.0, new float[24], Speaking: false));
        return Task.CompletedTask;
    }

    public Task StopAsync(CancellationToken cancellationToken = default) => Task.CompletedTask;
}
