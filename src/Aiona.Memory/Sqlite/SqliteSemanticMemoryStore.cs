using System.Globalization;
using Aiona.Core.Domain;
using Aiona.Memory.Abstractions;

namespace Aiona.Memory.Sqlite;

/// <summary>Tier 4 SQLite store for versioned Semantic Triples with contradiction closure.</summary>
public sealed class SqliteSemanticMemoryStore : ISemanticMemoryStore
{
    private readonly SqliteMemoryDatabase _db;

    public SqliteSemanticMemoryStore(SqliteMemoryDatabase db) => _db = db;

    public async Task AssertFactAsync(SemanticTriple triple, CancellationToken cancellationToken = default)
    {
        await using var conn = _db.OpenConnection();
        await using var tx = conn.BeginTransaction();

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
