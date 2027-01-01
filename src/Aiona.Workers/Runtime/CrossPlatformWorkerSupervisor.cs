using Aiona.Core.Platform;
using Aiona.Workers.Contracts;
using Serilog;

namespace Aiona.Workers.Runtime;

/// <summary>Cross-platform supervisor managing Python edge workers on Windows, macOS, Linux &amp; Raspberry Pi OS.</summary>
public sealed class CrossPlatformWorkerSupervisor : IWorkerSupervisor
{
    private readonly PlatformEnvironmentInfo _platform;
    private readonly object _gate = new();
    private readonly Dictionary<string, WorkerHealthStatus> _statuses = new(StringComparer.OrdinalIgnoreCase);
    private readonly List<WorkerDescriptor> _workers = [];
    private readonly ILogger _log = Log.ForContext<CrossPlatformWorkerSupervisor>();

    public CrossPlatformWorkerSupervisor(PlatformEnvironmentInfo? platform = null)
    {
        _platform = platform ?? PlatformEnvironmentInfo.Detect();
    }

    public IReadOnlyList<WorkerDescriptor> DiscoverDefaultWorkers(string repoRoot)
    {
        lock (_gate)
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
                if (!_statuses.ContainsKey(name))
                {
                    _statuses[name] = new WorkerHealthStatus(name, WorkerState.Stopped, descriptor.Endpoint, DateTimeOffset.UtcNow);
                }
            }

            return _workers.ToList();
        }
    }

    public IReadOnlyList<WorkerHealthStatus> GetStatuses()
    {
        lock (_gate)
        {
            return _statuses.Values.ToList();
        }
    }

    public void ReportStatus(string workerName, WorkerState state, string? message = null)
    {
        if (string.IsNullOrWhiteSpace(workerName)) return;

        lock (_gate)
        {
            var endpoint = _statuses.TryGetValue(workerName, out var existing)
                ? existing.Endpoint
                : _platform.CreateWorkerEndpoint(workerName);
            _statuses[workerName] = new WorkerHealthStatus(
                workerName,
                state,
                endpoint,
                DateTimeOffset.UtcNow,
                message);
        }
    }

    public Task StartAllAsync(CancellationToken cancellationToken = default)
    {
        var now = DateTimeOffset.UtcNow;
        List<WorkerDescriptor> snapshot;
        lock (_gate)
        {
            snapshot = _workers.ToList();
            foreach (var worker in snapshot)
            {
                cancellationToken.ThrowIfCancellationRequested();
                _statuses[worker.Name] = new WorkerHealthStatus(
                    worker.Name,
                    WorkerState.Healthy,
                    worker.Endpoint,
                    now,
                    $"Prepared ({_platform.Platform}/{_platform.Architecture})");
            }
        }

        foreach (var worker in snapshot)
        {
            _log.Information("Worker {Worker} ready on endpoint {Endpoint}", worker.Name, worker.Endpoint);
        }

        return Task.CompletedTask;
    }

    public Task StopAllAsync(CancellationToken cancellationToken = default)
    {
        var now = DateTimeOffset.UtcNow;
        lock (_gate)
        {
            foreach (var worker in _workers)
            {
                _statuses[worker.Name] = new WorkerHealthStatus(worker.Name, WorkerState.Stopped, worker.Endpoint, now);
            }
        }

        return Task.CompletedTask;
    }
}
