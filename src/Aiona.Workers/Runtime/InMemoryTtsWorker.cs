using System.Diagnostics;
using Aiona.Core.Domain;
using Aiona.Workers.Contracts;
using Serilog;

namespace Aiona.Workers.Runtime;

/// <summary>No-op/simulated TTS worker suitable for offline CLI runs, tests, and early Brain integration.</summary>
public sealed class InMemoryTtsWorker : ITtsWorker
{
    private readonly AiArchiveStore? _aiArchive;
    private CancellationTokenSource? _activeCts;
    private readonly ILogger _log = Log.ForContext<InMemoryTtsWorker>();

    public InMemoryTtsWorker(AiArchiveStore? aiArchive = null)
    {
        _aiArchive = aiArchive;
    }

    public async Task SpeakAsync(
        TtsSpeakRequest request,
        Action<CoronaTelemetry>? onTelemetry = null,
        CancellationToken cancellationToken = default)
    {
        _activeCts = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        var ct = _activeCts.Token;
        var sw = Stopwatch.StartNew();

        _log.Information("TTS speak [{Language}/{Voice}]: {Text}", request.Language, request.VoiceSpec, request.Text);
        var bands = new float[24];
        Array.Fill(bands, 0.35f);
        onTelemetry?.Invoke(new CoronaTelemetry(0.45, -18.0, bands, Speaking: true));

        await Task.Delay(20, ct);

        Array.Clear(bands);
        onTelemetry?.Invoke(new CoronaTelemetry(0.0, -120.0, bands, Speaking: false));
        sw.Stop();

        if (_aiArchive is not null && _aiArchive.IsActive)
        {
            try
            {
                await _aiArchive.RecordTtsAsync(
                    new AiArchiveRecord(
                        EventId: string.Empty,
                        Kind: "tts",
                        TurnId: request.TurnId,
                        CapturedAtUtc: DateTimeOffset.UtcNow,
                        Environment: _aiArchive.EnvironmentName,
                        Source: "inmemory_tts_worker",
                        Language: request.Language,
                        ModelId: request.VoiceSpec,
                        TtsVoice: request.VoiceSpec,
                        TtsText: request.Text,
                        TtsDurationSeconds: Math.Round(sw.Elapsed.TotalSeconds, 3),
                        TtsCompleted: true,
                        ElapsedMs: sw.ElapsedMilliseconds),
                    CancellationToken.None).ConfigureAwait(false);
            }
            catch (Exception ex)
            {
                _log.Debug(ex, "Skipped AI archive write for simulated TTS turn {TurnId}", request.TurnId);
            }
        }
    }

    public Task StopAsync(CancellationToken cancellationToken = default)
    {
        _activeCts?.Cancel();
        return Task.CompletedTask;
    }
}
