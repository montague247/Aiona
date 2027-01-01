namespace Aiona.Workers.Contracts;

public interface IWorkerSupervisor
{
    IReadOnlyList<WorkerDescriptor> DiscoverDefaultWorkers(string repoRoot);
    IReadOnlyList<WorkerHealthStatus> GetStatuses();
    Task StartAllAsync(CancellationToken cancellationToken = default);
    Task StopAllAsync(CancellationToken cancellationToken = default);
}
