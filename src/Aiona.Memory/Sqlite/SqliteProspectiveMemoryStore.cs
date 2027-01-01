using System.Globalization;
using Aiona.Memory.Abstractions;

namespace Aiona.Memory.Sqlite;

/// <summary>Tier 6 SQLite store for prospective reminders and speaker/event triggers.</summary>
public sealed class SqliteProspectiveMemoryStore : IProspectiveMemoryStore
{
    private readonly SqliteMemoryDatabase _db;

    public SqliteProspectiveMemoryStore(SqliteMemoryDatabase db) => _db = db;

    public async Task ScheduleAsync(ProspectiveIntention intention, CancellationToken cancellationToken = default)
    {
        await using var conn = _db.OpenConnection();
        await using var cmd = conn.CreateCommand();
        cmd.CommandText = """
            INSERT INTO prospective_intentions (
                intention_id, target_speaker_id, target_room, trigger_kind, trigger_at_utc,
                event_key, message, completed, created_at_utc
            ) VALUES ($id, $spk, $room, $kind, $at, $evt, $msg, $done, $created)
            ON CONFLICT(intention_id) DO UPDATE SET
                completed = excluded.completed,
                message = excluded.message;
            """;
        cmd.Parameters.AddWithValue("$id", intention.IntentionId);
        cmd.Parameters.AddWithValue("$spk", (object?)intention.TargetSpeakerId ?? DBNull.Value);
        cmd.Parameters.AddWithValue("$room", (object?)intention.TargetRoom ?? DBNull.Value);
        cmd.Parameters.AddWithValue("$kind", intention.TriggerKind.ToString());
        cmd.Parameters.AddWithValue("$at", (object?)intention.TriggerAtUtc?.ToString("O") ?? DBNull.Value);
        cmd.Parameters.AddWithValue("$evt", (object?)intention.EventKey ?? DBNull.Value);
        cmd.Parameters.AddWithValue("$msg", intention.Message);
        cmd.Parameters.AddWithValue("$done", intention.Completed ? 1 : 0);
        cmd.Parameters.AddWithValue("$created", intention.CreatedAtUtc.ToString("O"));
        await cmd.ExecuteNonQueryAsync(cancellationToken);
    }

    public async Task<IReadOnlyList<ProspectiveIntention>> GetDueAsync(
        DateTimeOffset nowUtc,
        string? activeSpeakerId = null,
        string? activeRoom = null,
        string? eventKey = null,
        CancellationToken cancellationToken = default)
    {
        var list = new List<ProspectiveIntention>();
        await using var conn = _db.OpenConnection();
        await using var cmd = conn.CreateCommand();
        cmd.CommandText = """
            SELECT intention_id, target_speaker_id, target_room, trigger_kind, trigger_at_utc,
                   event_key, message, completed, created_at_utc
            FROM prospective_intentions
            WHERE completed = 0;
            """;

        await using var reader = await cmd.ExecuteReaderAsync(cancellationToken);
        while (await reader.ReadAsync(cancellationToken))
        {
            var kind = Enum.TryParse<ProspectiveTriggerKind>(reader.GetString(3), out var k)
                ? k
                : ProspectiveTriggerKind.Time;
            var targetSpk = reader.IsDBNull(1) ? null : reader.GetString(1);
            var targetRoom = reader.IsDBNull(2) ? null : reader.GetString(2);
            DateTimeOffset? triggerAt = reader.IsDBNull(4)
                ? null
                : DateTimeOffset.Parse(reader.GetString(4), CultureInfo.InvariantCulture);
            var evtKey = reader.IsDBNull(5) ? null : reader.GetString(5);

            var isDue = kind switch
            {
                ProspectiveTriggerKind.Time or ProspectiveTriggerKind.Cron => triggerAt is not null && triggerAt <= nowUtc,
                ProspectiveTriggerKind.SpeakerArrival => !string.IsNullOrEmpty(activeSpeakerId)
                    && (string.IsNullOrEmpty(targetSpk) || string.Equals(targetSpk, activeSpeakerId, StringComparison.OrdinalIgnoreCase))
                    && (string.IsNullOrEmpty(targetRoom) || string.Equals(targetRoom, activeRoom, StringComparison.OrdinalIgnoreCase)),
                ProspectiveTriggerKind.Event => !string.IsNullOrEmpty(eventKey) && string.Equals(evtKey, eventKey, StringComparison.OrdinalIgnoreCase),
                _ => false
            };

            if (!isDue) continue;

            list.Add(new ProspectiveIntention(
                IntentionId: reader.GetString(0),
                TargetSpeakerId: targetSpk,
                TargetRoom: targetRoom,
                TriggerKind: kind,
                TriggerAtUtc: triggerAt,
                EventKey: evtKey,
                Message: reader.GetString(6),
                Completed: reader.GetInt32(7) == 1,
                CreatedAtUtc: DateTimeOffset.Parse(reader.GetString(8), CultureInfo.InvariantCulture)));
        }

        return list;
    }

    public async Task MarkCompletedAsync(string intentionId, CancellationToken cancellationToken = default)
    {
        await using var conn = _db.OpenConnection();
        await using var cmd = conn.CreateCommand();
        cmd.CommandText = "UPDATE prospective_intentions SET completed = 1 WHERE intention_id = $id;";
        cmd.Parameters.AddWithValue("$id", intentionId);
        await cmd.ExecuteNonQueryAsync(cancellationToken);
    }
}
