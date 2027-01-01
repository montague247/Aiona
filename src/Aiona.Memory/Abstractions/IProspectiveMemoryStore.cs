namespace Aiona.Memory.Abstractions;

public interface IProspectiveMemoryStore
{
    Task ScheduleAsync(ProspectiveIntention intention, CancellationToken cancellationToken = default);
    Task<IReadOnlyList<ProspectiveIntention>> GetDueAsync(
        DateTimeOffset nowUtc,
        string? activeSpeakerId = null,
        string? activeRoom = null,
        string? eventKey = null,
        CancellationToken cancellationToken = default);
    Task MarkCompletedAsync(string intentionId, CancellationToken cancellationToken = default);
}
