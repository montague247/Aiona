using System.Globalization;
using Aiona.Core.Domain;
using Aiona.Memory.Abstractions;

namespace Aiona.Memory.Sqlite;

/// <summary>Tier 4/5/6 SQLite stores for Semantic Triples, Procedural Skills, and Prospective Intentions.</summary>
public sealed class SqliteSemanticMemoryStore : ISemanticMemoryStore
{
    private readonly SqliteMemoryDatabase _db;

    public SqliteSemanticMemoryStore(SqliteMemoryDatabase db) => _db = db;

    public async Task AssertFactAsync(SemanticTriple triple, CancellationToken cancellationToken = default)
    {
        await using var conn = _db.OpenConnection();
        await using var tx = conn.BeginTransaction();

        // Contradiction resolution: close any previously active triple for the same (Subject, Predicate, Owner, Visibility).
        await using (var closeCmd = conn.CreateCommand())
        {
            closeCmd.Transaction = tx;
            closeCmd.CommandText = """
                UPDATE semantic_triples
                SET valid_until_utc = $now
                WHERE subject = $sub
                  AND predicate = $pred
                  AND visibility = $vis
                  AND (($owner IS NULL AND owner_speaker_id IS NULL) OR owner_speaker_id = $owner)
                  AND valid_until_utc IS NULL;
                """;
            closeCmd.Parameters.AddWithValue("$now", triple.ValidFromUtc.ToString("O"));
            closeCmd.Parameters.AddWithValue("$sub", triple.Subject);
            closeCmd.Parameters.AddWithValue("$pred", triple.Predicate);
            closeCmd.Parameters.AddWithValue("$vis", triple.Visibility.ToString());
            closeCmd.Parameters.AddWithValue("$owner", (object?)triple.OwnerSpeakerId ?? DBNull.Value);
            await closeCmd.ExecuteNonQueryAsync(cancellationToken);
        }

        await using (var insertCmd = conn.CreateCommand())
        {
            insertCmd.Transaction = tx;
            insertCmd.CommandText = """
                INSERT INTO semantic_triples (
                    triple_id, subject, predicate, object_value, owner_speaker_id,
                    visibility, confidence, source_episode_id, valid_from_utc, valid_until_utc, embedding_blob
                ) VALUES ($id, $sub, $pred, $obj, $owner, $vis, $conf, $ep, $from, $until, $emb);
                """;
            insertCmd.Parameters.AddWithValue("$id", triple.TripleId);
            insertCmd.Parameters.AddWithValue("$sub", triple.Subject);
            insertCmd.Parameters.AddWithValue("$pred", triple.Predicate);
            insertCmd.Parameters.AddWithValue("$obj", triple.ObjectValue);
            insertCmd.Parameters.AddWithValue("$owner", (object?)triple.OwnerSpeakerId ?? DBNull.Value);
            insertCmd.Parameters.AddWithValue("$vis", triple.Visibility.ToString());
            insertCmd.Parameters.AddWithValue("$conf", triple.Confidence);
            insertCmd.Parameters.AddWithValue("$ep", (object?)triple.SourceEpisodeId ?? DBNull.Value);
            insertCmd.Parameters.AddWithValue("$from", triple.ValidFromUtc.ToString("O"));
            insertCmd.Parameters.AddWithValue("$until", (object?)triple.ValidUntilUtc?.ToString("O") ?? DBNull.Value);
            insertCmd.Parameters.AddWithValue("$emb", (object?)SqliteMemoryDatabase.EncodeVector(triple.Embedding) ?? DBNull.Value);
            await insertCmd.ExecuteNonQueryAsync(cancellationToken);
        }

        await tx.CommitAsync(cancellationToken);
    }

    public async Task<IReadOnlyList<SemanticTriple>> QueryFactsAsync(
        string queryText,
        SpeakerIdentity speaker,
        int limit = 8,
        CancellationToken cancellationToken = default)
    {
        var allowPrivate = speaker.TrustLevel >= SpeakerTrustLevel.Verified;
        var results = new List<(SemanticTriple Triple, int Score)>();
        var terms = queryText.Split([' ', ',', '.', '?', '!'], StringSplitOptions.RemoveEmptyEntries);

        await using var conn = _db.OpenConnection();
        await using var cmd = conn.CreateCommand();
        cmd.CommandText = """
            SELECT triple_id, subject, predicate, object_value, owner_speaker_id,
                   visibility, confidence, source_episode_id, valid_from_utc, valid_until_utc
            FROM semantic_triples
            WHERE valid_until_utc IS NULL
              AND (visibility IN ('Household', 'System') OR ($allowPriv = 1 AND visibility = 'Private' AND owner_speaker_id = $spk))
            ORDER BY valid_from_utc DESC
            LIMIT 100;
            """;
        cmd.Parameters.AddWithValue("$allowPriv", allowPrivate ? 1 : 0);
        cmd.Parameters.AddWithValue("$spk", speaker.SpeakerId);

        await using var reader = await cmd.ExecuteReaderAsync(cancellationToken);
        while (await reader.ReadAsync(cancellationToken))
        {
            var triple = new SemanticTriple(
                TripleId: reader.GetString(0),
                Subject: reader.GetString(1),
                Predicate: reader.GetString(2),
                ObjectValue: reader.GetString(3),
                OwnerSpeakerId: reader.IsDBNull(4) ? null : reader.GetString(4),
                Visibility: Enum.TryParse<MemoryVisibility>(reader.GetString(5), out var v) ? v : MemoryVisibility.Household,
                Confidence: reader.GetDouble(6),
                SourceEpisodeId: reader.IsDBNull(7) ? null : reader.GetString(7),
                ValidFromUtc: DateTimeOffset.Parse(reader.GetString(8), CultureInfo.InvariantCulture),
                ValidUntilUtc: reader.IsDBNull(9) ? null : DateTimeOffset.Parse(reader.GetString(9), CultureInfo.InvariantCulture));

            var haystack = $"{triple.Subject} {triple.Predicate} {triple.ObjectValue}";
            var hits = terms.Count(t => t.Length >= 2 && haystack.Contains(t, StringComparison.OrdinalIgnoreCase));
            results.Add((triple, hits));
        }

        return results
            .OrderByDescending(x => x.Score)
            .ThenByDescending(x => x.Triple.Confidence)
            .Take(Math.Max(1, limit))
            .Select(x => x.Triple)
            .ToList();
    }
}

public sealed class SqliteProceduralMemoryStore : IProceduralMemoryStore
{
    private readonly SqliteMemoryDatabase _db;

    public SqliteProceduralMemoryStore(SqliteMemoryDatabase db) => _db = db;

    public async Task UpsertSkillAsync(ProceduralSkill skill, CancellationToken cancellationToken = default)
    {
        await using var conn = _db.OpenConnection();
        await using var cmd = conn.CreateCommand();
        cmd.CommandText = """
            INSERT INTO procedural_skills (
                skill_id, trigger_phrase, owner_speaker_id, visibility, description, steps_joined, success_count, updated_at_utc
            ) VALUES ($id, $trig, $owner, $vis, $desc, $steps, $cnt, $upd)
            ON CONFLICT(skill_id) DO UPDATE SET
                trigger_phrase = excluded.trigger_phrase,
                description = excluded.description,
                steps_joined = excluded.steps_joined,
                success_count = excluded.success_count,
                updated_at_utc = excluded.updated_at_utc;
            """;
        cmd.Parameters.AddWithValue("$id", skill.SkillId);
        cmd.Parameters.AddWithValue("$trig", skill.TriggerPhrase);
        cmd.Parameters.AddWithValue("$owner", (object?)skill.OwnerSpeakerId ?? DBNull.Value);
        cmd.Parameters.AddWithValue("$vis", skill.Visibility.ToString());
        cmd.Parameters.AddWithValue("$desc", skill.Description);
        cmd.Parameters.AddWithValue("$steps", string.Join("\n", skill.Steps));
        cmd.Parameters.AddWithValue("$cnt", skill.SuccessCount);
        cmd.Parameters.AddWithValue("$upd", skill.UpdatedAtUtc.ToString("O"));
        await cmd.ExecuteNonQueryAsync(cancellationToken);
    }

    public async Task<IReadOnlyList<ProceduralSkill>> MatchSkillsAsync(
        string utterance,
        string? speakerId,
        int limit = 3,
        CancellationToken cancellationToken = default)
    {
        var matches = new List<ProceduralSkill>();
        await using var conn = _db.OpenConnection();
        await using var cmd = conn.CreateCommand();
        cmd.CommandText = """
            SELECT skill_id, trigger_phrase, owner_speaker_id, visibility, description, steps_joined, success_count, updated_at_utc
            FROM procedural_skills
            WHERE visibility IN ('Household', 'System') OR ($spk IS NOT NULL AND owner_speaker_id = $spk)
            ORDER BY success_count DESC
            LIMIT 50;
            """;
        cmd.Parameters.AddWithValue("$spk", (object?)speakerId ?? DBNull.Value);

        await using var reader = await cmd.ExecuteReaderAsync(cancellationToken);
        while (await reader.ReadAsync(cancellationToken))
        {
            var trig = reader.GetString(1);
            var desc = reader.GetString(4);
            if (!utterance.Contains(trig, StringComparison.OrdinalIgnoreCase) &&
                !trig.Split(' ').Any(w => w.Length >= 3 && utterance.Contains(w, StringComparison.OrdinalIgnoreCase)))
            {
                continue;
            }

            matches.Add(new ProceduralSkill(
                SkillId: reader.GetString(0),
                TriggerPhrase: trig,
                OwnerSpeakerId: reader.IsDBNull(2) ? null : reader.GetString(2),
                Visibility: Enum.TryParse<MemoryVisibility>(reader.GetString(3), out var v) ? v : MemoryVisibility.Household,
                Description: desc,
                Steps: reader.GetString(5).Split('\n', StringSplitOptions.RemoveEmptyEntries),
                SuccessCount: reader.GetInt32(6),
                UpdatedAtUtc: DateTimeOffset.Parse(reader.GetString(7), CultureInfo.InvariantCulture)));
        }

        return matches.Take(Math.Max(1, limit)).ToList();
    }
}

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
