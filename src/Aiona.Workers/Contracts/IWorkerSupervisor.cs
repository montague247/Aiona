namespace Aiona.Workers.Contracts;

public interface IWorkerSupervisor
{
    IReadOnlyList<WorkerDescriptor> DiscoverDefaultWorkers(string repoRoot);
    IReadOnlyList<WorkerHealthStatus> GetStatuses();
    void ReportStatus(string workerName, WorkerState state, string? message = null);
    Task StartAllAsync(CancellationToken cancellationToken = default);
    Task StopAllAsync(CancellationToken cancellationToken = default);
}
