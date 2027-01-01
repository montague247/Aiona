using Aiona.Core.Domain;
using Aiona.Workers.Contracts;
using Serilog;

namespace Aiona.Workers.Runtime;

/// <summary>No-op/simulated TTS worker suitable for offline CLI runs, tests, and early Brain integration.</summary>
public sealed class InMemoryTtsWorker : ITtsWorker
{
    private CancellationTokenSource? _activeCts;
    private readonly ILogger _log = Log.ForContext<InMemoryTtsWorker>();

    public async Task SpeakAsync(
        TtsSpeakRequest request,
        Action<CoronaTelemetry>? onTelemetry = null,
        CancellationToken cancellationToken = default)
    {
        _activeCts = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        var ct = _activeCts.Token;

        _log.Information("TTS speak [{Language}/{Voice}]: {Text}", request.Language, request.VoiceSpec, request.Text);
        var bands = new float[24];
        Array.Fill(bands, 0.35f);
        onTelemetry?.Invoke(new CoronaTelemetry(0.45, -18.0, bands, Speaking: true));

        await Task.Delay(20, ct);

        Array.Clear(bands);
        onTelemetry?.Invoke(new CoronaTelemetry(0.0, -120.0, bands, Speaking: false));
    }

    public Task StopAsync(CancellationToken cancellationToken = default)
    {
        _activeCts?.Cancel();
        return Task.CompletedTask;
    }
}
