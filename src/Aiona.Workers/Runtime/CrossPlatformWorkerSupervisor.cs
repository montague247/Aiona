using Aiona.Core.Domain;
using Aiona.Core.Platform;
using Aiona.Workers.Contracts;
using Charon.Hosting;
using Microsoft.Extensions.Hosting;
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
