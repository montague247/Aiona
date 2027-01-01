using Aiona.Brain.Abstractions;
using Aiona.Core.Domain;
using Aiona.Workers.Contracts;
using Charon.Hosting;

namespace Aiona.Host;

internal sealed class BrainInactivityMonitorWorker : WorkerBase
{
    private readonly IAionaBrain _brain;
    private readonly IContinuousVoiceWorker _voiceWorker;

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
        var timedOut = await _brain.CheckInactivityTimeoutAsync(DateTimeOffset.UtcNow, cancellationToken);
        if (timedOut)
        {
            await _voiceWorker.SetListeningModeAsync(BrainMode.Standby, cancellationToken);
        }
    }
}
