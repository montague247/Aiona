using Aiona.Brain.Abstractions;
using Aiona.Core.Domain;
using Aiona.Workers.Contracts;
using Charon.Hosting;
using Serilog;

namespace Aiona.Host;

internal sealed class BrainInactivityMonitorWorker : WorkerBase
{
    private static readonly TimeSpan LogInterval = TimeSpan.FromSeconds(9.8);

    private readonly IAionaBrain _brain;
    private readonly IContinuousVoiceWorker _voiceWorker;
    private readonly Serilog.ILogger _log = Log.ForContext<BrainInactivityMonitorWorker>();
    private DateTimeOffset? _lastLoggedUtc;

    public BrainInactivityMonitorWorker(
        IHostApplicationLifetime lifetime,
        IAionaBrain brain,
        IContinuousVoiceWorker voiceWorker)
        : base(lifetime)
    {
        _brain = brain;
        _voiceWorker = voiceWorker;
    }

    protected override async Task OnExecute(CancellationToken cancellationToken)
    {
        var now = DateTimeOffset.UtcNow;
        var timedOut = await _brain.CheckInactivityTimeoutAsync(now, cancellationToken);
        if (timedOut)
        {
            _lastLoggedUtc = null;
            await _voiceWorker.SetListeningModeAsync(BrainMode.Standby, cancellationToken);
            return;
        }

        var snapshot = _brain.GetSnapshot();
        if (snapshot.Mode != BrainMode.ActiveListening || snapshot.InactivityRemainingSeconds is not { } remaining)
        {
            _lastLoggedUtc = null;
            return;
        }

        if (_lastLoggedUtc is null)
        {
            _lastLoggedUtc = now;
            return;
        }

        if (now - _lastLoggedUtc.Value >= LogInterval)
        {
            _lastLoggedUtc = now;
            var remainingSec = Math.Max(0, (int)Math.Round(remaining));
            var totalSec = Math.Max(0, (int)Math.Round(snapshot.InactivityTimeoutSeconds));
            _log.Information(
                "Inactivity timeout remaining: {RemainingSeconds}s (timeout={TimeoutSeconds}s)",
                remainingSec,
                totalSec);
        }
    }
}
