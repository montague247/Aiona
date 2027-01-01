using Aiona.Workers.Contracts;
using Charon.Hosting;
using Microsoft.Extensions.Hosting;

namespace Aiona.Workers.Runtime;

/// <summary>Charon.Hosting-backed hosted worker executing periodic health checks and supervisor lifecycle.</summary>
public sealed class WorkerSupervisorHostedService : WorkerBase
{
    private readonly IWorkerSupervisor _supervisor;
    private readonly string _repoRoot;

    public WorkerSupervisorHostedService(
        IHostApplicationLifetime lifetime,
        IWorkerSupervisor supervisor,
        IServiceOptions options)
        : base(lifetime)
    {
        _supervisor = supervisor;
        _repoRoot = Path.GetDirectoryName(options.ConfigPath) ?? Environment.CurrentDirectory;
    }

    protected override Task OnStart(CancellationToken cancellationToken)
    {
        _supervisor.DiscoverDefaultWorkers(_repoRoot);
        return _supervisor.StartAllAsync(cancellationToken);
    }

    protected override Task OnStop(CancellationToken cancellationToken) =>
        _supervisor.StopAllAsync(cancellationToken);
}
