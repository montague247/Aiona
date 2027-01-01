using System.Globalization;
using Aiona.Memory.Abstractions;

namespace Aiona.Memory.Sqlite;

/// <summary>Tier 5 SQLite store for learned procedural skills and spoken macros.</summary>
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
