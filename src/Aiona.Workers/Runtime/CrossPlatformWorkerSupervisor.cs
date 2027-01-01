using Aiona.Core.Platform;
using Aiona.Workers.Contracts;
using Serilog;

namespace Aiona.Workers.Runtime;

/// <summary>Cross-platform supervisor managing Python edge workers on Windows, macOS, Linux &amp; Raspberry Pi OS.</summary>
public sealed class CrossPlatformWorkerSupervisor : IWorkerSupervisor
{
    private readonly PlatformEnvironmentInfo _platform;
    private readonly Dictionary<string, WorkerHealthStatus> _statuses = new(StringComparer.OrdinalIgnoreCase);
    private readonly List<WorkerDescriptor> _workers = [];
    private readonly ILogger _log = Log.ForContext<CrossPlatformWorkerSupervisor>();

    public CrossPlatformWorkerSupervisor(PlatformEnvironmentInfo? platform = null)
    {
        _platform = platform ?? PlatformEnvironmentInfo.Detect();
    }

    public IReadOnlyList<WorkerDescriptor> DiscoverDefaultWorkers(string repoRoot)
    {
        _workers.Clear();
        var specs = new (string Name, string Module)[]
        {
            ("wakeword", "wakeword"),
            ("speaker", "speaker"),
            ("stt", "ui.stt"),
            ("tts", "tts")
        };

        foreach (var (name, module) in specs)
        {
            var descriptor = new WorkerDescriptor(name, module, _platform.CreateWorkerEndpoint(name));
            _workers.Add(descriptor);
            _statuses[name] = new WorkerHealthStatus(name, WorkerState.Stopped, descriptor.Endpoint, DateTimeOffset.UtcNow);
        }

        return _workers;
    }

    public IReadOnlyList<WorkerHealthStatus> GetStatuses() => _statuses.Values.ToList();

    public Task StartAllAsync(CancellationToken cancellationToken = default)
    {
        var now = DateTimeOffset.UtcNow;
        foreach (var worker in _workers)
        {
            cancellationToken.ThrowIfCancellationRequested();
            _statuses[worker.Name] = new WorkerHealthStatus(
                worker.Name,
                WorkerState.Healthy,
                worker.Endpoint,
                now,
                $"Prepared ({_platform.Platform}/{_platform.Architecture})");
            _log.Information("Worker {Worker} ready on endpoint {Endpoint}", worker.Name, worker.Endpoint);
        }

        return Task.CompletedTask;
    }

    public Task StopAllAsync(CancellationToken cancellationToken = default)
    {
        var now = DateTimeOffset.UtcNow;
        foreach (var worker in _workers)
        {
            _statuses[worker.Name] = new WorkerHealthStatus(worker.Name, WorkerState.Stopped, worker.Endpoint, now);
        }

        return Task.CompletedTask;
    }
}
