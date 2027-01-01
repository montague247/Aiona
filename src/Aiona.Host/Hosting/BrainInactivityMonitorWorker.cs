using Aiona.Brain.Abstractions;
using Charon.Hosting;

namespace Aiona.Host;

internal sealed class BrainInactivityMonitorWorker : WorkerBase
{
    private readonly IAionaBrain _brain;

    public BrainInactivityMonitorWorker(IHostApplicationLifetime lifetime, IAionaBrain brain)
        : base(lifetime)
    {
        _brain = brain;
    }

    protected override async Task OnExecute(CancellationToken cancellationToken)
    {
        await _brain.CheckInactivityTimeoutAsync(DateTimeOffset.UtcNow, cancellationToken);
    }
}
