namespace Aiona.Workers.Contracts;

public sealed record WorkerHealthStatus(
    string Name,
    WorkerState State,
    string Endpoint,
    DateTimeOffset CheckedAtUtc,
    string? Message = null);
