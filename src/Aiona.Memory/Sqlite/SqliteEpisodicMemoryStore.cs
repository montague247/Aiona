using System.Globalization;
using Aiona.Core.Domain;
using Aiona.Memory.Abstractions;

namespace Aiona.Memory.Sqlite;

/// <summary>SQLite + FTS5 + SIMD TensorPrimitives hybrid episodic store with strict speaker isolation.</summary>
public sealed class SqliteEpisodicMemoryStore : IEpisodicMemoryStore
{
    private readonly SqliteMemoryDatabase _db;

    public SqliteEpisodicMemoryStore(SqliteMemoryDatabase db)
    {
        _db = db;
    }

    public async Task SaveAsync(EpisodicRecord record, CancellationToken cancellationToken = default)
    {
        await using var conn = _db.OpenConnection();
        await using var cmd = conn.CreateCommand();
        cmd.CommandText = """
            INSERT INTO episodes (
                episode_id, speaker_id, visibility, occurred_at_utc, language, room,
                summary, entities_joined, importance, recall_count, last_recalled_at_utc, embedding_blob
            ) VALUES (
                $id, $speaker, $vis, $occ, $lang, $room,
                $sum, $ent, $imp, $rc, $lra, $emb
            )
            ON CONFLICT(episode_id) DO UPDATE SET
                summary = excluded.summary,
                entities_joined = excluded.entities_joined,
                importance = excluded.importance,
                embedding_blob = excluded.embedding_blob;
            """;
        cmd.Parameters.AddWithValue("$id", record.EpisodeId);
        cmd.Parameters.AddWithValue("$speaker", (object?)record.SpeakerId ?? DBNull.Value);
        cmd.Parameters.AddWithValue("$vis", record.Visibility.ToString());
        cmd.Parameters.AddWithValue("$occ", record.OccurredAtUtc.ToString("O"));
        cmd.Parameters.AddWithValue("$lang", record.Language);
        cmd.Parameters.AddWithValue("$room", record.Room);
        cmd.Parameters.AddWithValue("$sum", record.Summary);
        cmd.Parameters.AddWithValue("$ent", string.Join("|", record.Entities));
        cmd.Parameters.AddWithValue("$imp", record.Importance);
        cmd.Parameters.AddWithValue("$rc", record.RecallCount);
        cmd.Parameters.AddWithValue("$lra", (object?)record.LastRecalledAtUtc?.ToString("O") ?? DBNull.Value);
        var emb = SqliteMemoryDatabase.EncodeVector(record.Embedding);
        cmd.Parameters.AddWithValue("$emb", (object?)emb ?? DBNull.Value);
        await cmd.ExecuteNonQueryAsync(cancellationToken);
    }

    public async Task<IReadOnlyList<EpisodicRecord>> SearchAsync(
        string queryText,
        SpeakerIdentity speaker,
        int limit = 6,
        float[]? queryEmbedding = null,
        CancellationToken cancellationToken = default)
    {
        var allowPrivate = speaker.TrustLevel >= SpeakerTrustLevel.Verified;
        var candidates = new List<(EpisodicRecord Record, double FtsScore)>();
        var tokens = TokenizeForFts(queryText);

        await using var conn = _db.OpenConnection();
        await using var cmd = conn.CreateCommand();

        if (tokens.Count > 0)
        {
            var matchQuery = string.Join(" OR ", tokens);
            cmd.CommandText = """
                SELECT e.episode_id, e.speaker_id, e.visibility, e.occurred_at_utc, e.language, e.room,
                       e.summary, e.entities_joined, e.importance, e.recall_count, e.last_recalled_at_utc,
                       e.embedding_blob, bm25(episodes_fts) AS rank_score
                FROM episodes_fts f
                JOIN episodes e ON e.rowid = f.rowid
                WHERE episodes_fts MATCH $match
                  AND (e.visibility = 'Household' OR ($allowPriv = 1 AND e.visibility = 'Private' AND e.speaker_id = $spk))
                LIMIT 50;
                """;
            cmd.Parameters.AddWithValue("$match", matchQuery);
        }
        else
        {
            cmd.CommandText = """
                SELECT episode_id, speaker_id, visibility, occurred_at_utc, language, room,
                       summary, entities_joined, importance, recall_count, last_recalled_at_utc,
                       embedding_blob, 0.0 AS rank_score
                FROM episodes
                WHERE visibility = 'Household' OR ($allowPriv = 1 AND visibility = 'Private' AND speaker_id = $spk)
                ORDER BY occurred_at_utc DESC
                LIMIT 50;
                """;
        }

        cmd.Parameters.AddWithValue("$allowPriv", allowPrivate ? 1 : 0);
        cmd.Parameters.AddWithValue("$spk", speaker.SpeakerId);

        await using var reader = await cmd.ExecuteReaderAsync(cancellationToken);
        while (await reader.ReadAsync(cancellationToken))
        {
            var entitiesRaw = reader.GetString(7);
            var entities = string.IsNullOrEmpty(entitiesRaw)
                ? []
                : entitiesRaw.Split('|', StringSplitOptions.RemoveEmptyEntries);
            var rec = new EpisodicRecord(
                EpisodeId: reader.GetString(0),
                SpeakerId: reader.IsDBNull(1) ? null : reader.GetString(1),
                Visibility: Enum.TryParse<MemoryVisibility>(reader.GetString(2), out var v) ? v : MemoryVisibility.Household,
                OccurredAtUtc: DateTimeOffset.Parse(reader.GetString(3), CultureInfo.InvariantCulture),
                Language: reader.GetString(4),
                Room: reader.GetString(5),
                Summary: reader.GetString(6),
                Entities: entities,
                Importance: reader.GetDouble(8),
                RecallCount: reader.GetInt32(9),
                LastRecalledAtUtc: reader.IsDBNull(10) ? null : DateTimeOffset.Parse(reader.GetString(10), CultureInfo.InvariantCulture),
                Embedding: reader.IsDBNull(11) ? null : SqliteMemoryDatabase.DecodeVector((byte[])reader[11]));
            var bm25 = Math.Abs(reader.GetDouble(12));
            candidates.Add((rec, bm25));
        }

        // Also include recent non-FTS candidates if queryEmbedding is provided so pure semantic hits are never missed.
        if (queryEmbedding is { Length: > 0 } && candidates.Count < 25)
        {
            await using var recentCmd = conn.CreateCommand();
            recentCmd.CommandText = """
                SELECT episode_id, speaker_id, visibility, occurred_at_utc, language, room,
                       summary, entities_joined, importance, recall_count, last_recalled_at_utc, embedding_blob
                FROM episodes
                WHERE (visibility = 'Household' OR ($allowPriv = 1 AND visibility = 'Private' AND speaker_id = $spk))
                  AND embedding_blob IS NOT NULL
                ORDER BY occurred_at_utc DESC
                LIMIT 50;
                """;
            recentCmd.Parameters.AddWithValue("$allowPriv", allowPrivate ? 1 : 0);
            recentCmd.Parameters.AddWithValue("$spk", speaker.SpeakerId);
            var seen = candidates.Select(c => c.Record.EpisodeId).ToHashSet(StringComparer.Ordinal);
            await using var rr = await recentCmd.ExecuteReaderAsync(cancellationToken);
            while (await rr.ReadAsync(cancellationToken))
            {
                var id = rr.GetString(0);
                if (!seen.Add(id)) continue;
                var entitiesRaw = rr.GetString(7);
                var rec = new EpisodicRecord(
                    EpisodeId: id,
                    SpeakerId: rr.IsDBNull(1) ? null : rr.GetString(1),
                    Visibility: Enum.TryParse<MemoryVisibility>(rr.GetString(2), out var v) ? v : MemoryVisibility.Household,
                    OccurredAtUtc: DateTimeOffset.Parse(rr.GetString(3), CultureInfo.InvariantCulture),
                    Language: rr.GetString(4),
                    Room: rr.GetString(5),
                    Summary: rr.GetString(6),
                    Entities: string.IsNullOrEmpty(entitiesRaw) ? [] : entitiesRaw.Split('|', StringSplitOptions.RemoveEmptyEntries),
                    Importance: rr.GetDouble(8),
                    RecallCount: rr.GetInt32(9),
                    LastRecalledAtUtc: rr.IsDBNull(10) ? null : DateTimeOffset.Parse(rr.GetString(10), CultureInfo.InvariantCulture),
                    Embedding: rr.IsDBNull(11) ? null : SqliteMemoryDatabase.DecodeVector((byte[])rr[11]));
                candidates.Add((rec, 0.0));
            }
        }

        var now = DateTimeOffset.UtcNow;
        return candidates
            .Select(c =>
            {
                var ageDays = Math.Max(0.0, (now - c.Record.OccurredAtUtc).TotalDays);
                var recency = Math.Exp(-0.05 * ageDays);
                var vectorScore = 0.0;
                if (queryEmbedding is { Length: > 0 } && c.Record.Embedding is { Length: > 0 } emb && emb.Length == queryEmbedding.Length)
                {
                    vectorScore = Math.Max(0.0, CosineSimilarity(queryEmbedding, emb));
                }

                var lexicalScore = 1.0 / (1.0 + c.FtsScore);
                var composite = 0.45 * vectorScore + 0.30 * lexicalScore + 0.15 * recency + 0.10 * c.Record.Importance;
                return (c.Record, composite);
            })
            .OrderByDescending(x => x.composite)
            .Take(Math.Max(1, limit))
            .Select(x => x.Record)
            .ToList();
    }

    public async Task<int> DeleteRecentAsync(string? speakerId, DateTimeOffset sinceUtc, CancellationToken cancellationToken = default)
    {
        await using var conn = _db.OpenConnection();
        await using var cmd = conn.CreateCommand();
        cmd.CommandText = """
            DELETE FROM episodes
            WHERE occurred_at_utc >= $since
              AND ($spk IS NULL OR speaker_id = $spk);
            """;
        cmd.Parameters.AddWithValue("$since", sinceUtc.ToString("O"));
        cmd.Parameters.AddWithValue("$spk", (object?)speakerId ?? DBNull.Value);
        return await cmd.ExecuteNonQueryAsync(cancellationToken);
    }

    private static List<string> TokenizeForFts(string text)
    {
        var results = new List<string>();
        foreach (var raw in text.Split([' ', '\t', '\r', '\n', ',', '.', '!', '?', ':', ';', '"', '\''], StringSplitOptions.RemoveEmptyEntries))
        {
            var cleaned = new string(raw.Where(char.IsLetterOrDigit).ToArray());
            if (cleaned.Length >= 2)
            {
                results.Add(cleaned);
            }
        }

        return results.Distinct(StringComparer.OrdinalIgnoreCase).Take(8).ToList();
    }

    private static double CosineSimilarity(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        double dot = 0.0, normA = 0.0, normB = 0.0;
        for (var i = 0; i < a.Length; i++)
        {
            double x = a[i];
            double y = b[i];
            dot += x * y;
            normA += x * x;
            normB += y * y;
        }

        var denom = Math.Sqrt(normA) * Math.Sqrt(normB);
        return denom > 1e-9 ? dot / denom : 0.0;
    }
}
