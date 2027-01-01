using System.Runtime.InteropServices;
using Microsoft.Data.Sqlite;

namespace Aiona.Memory.Sqlite;

/// <summary>Cross-platform SQLite WAL schema and connection helper (100% NativeAOT ADO.NET).</summary>
public sealed class SqliteMemoryDatabase : IDisposable
{
    private readonly SqliteConnection? _inMemoryKeepAlive;

    public string ConnectionString { get; }

    public SqliteMemoryDatabase(string databasePath)
    {
        var isMemory = string.Equals(databasePath, ":memory:", StringComparison.OrdinalIgnoreCase);
        if (!isMemory)
        {
            var fullPath = Path.GetFullPath(databasePath);
            var dir = Path.GetDirectoryName(fullPath);
            if (!string.IsNullOrEmpty(dir))
            {
                Directory.CreateDirectory(dir);
            }

            ConnectionString = new SqliteConnectionStringBuilder
            {
                DataSource = fullPath,
                Mode = SqliteOpenMode.ReadWriteCreate,
                Cache = SqliteCacheMode.Shared
            }.ToString();
        }
        else
        {
            var dbName = $"aiona_mem_{Guid.NewGuid():N}";
            ConnectionString = $"Data Source={dbName};Mode=Memory;Cache=Shared";
            _inMemoryKeepAlive = new SqliteConnection(ConnectionString);
            _inMemoryKeepAlive.Open();
        }
    }

    public SqliteConnection OpenConnection()
    {
        var conn = new SqliteConnection(ConnectionString);
        conn.Open();
        return conn;
    }

    public void Dispose()
    {
        _inMemoryKeepAlive?.Dispose();
    }

    public void InitializeSchema()
    {
        using var conn = OpenConnection();
        using var cmd = conn.CreateCommand();
        cmd.CommandText = """
            PRAGMA journal_mode = WAL;
            PRAGMA synchronous = NORMAL;

            CREATE TABLE IF NOT EXISTS episodes (
                episode_id TEXT PRIMARY KEY,
                speaker_id TEXT NULL,
                visibility TEXT NOT NULL,
                occurred_at_utc TEXT NOT NULL,
                language TEXT NOT NULL,
                room TEXT NOT NULL,
                summary TEXT NOT NULL,
                entities_joined TEXT NOT NULL,
                importance REAL NOT NULL,
                recall_count INTEGER NOT NULL DEFAULT 0,
                last_recalled_at_utc TEXT NULL,
                embedding_blob BLOB NULL
            );

            CREATE VIRTUAL TABLE IF NOT EXISTS episodes_fts USING fts5(
                episode_id UNINDEXED,
                summary,
                entities_joined,
                content='episodes',
                content_rowid='rowid'
            );

            CREATE TRIGGER IF NOT EXISTS episodes_ai AFTER INSERT ON episodes BEGIN
                INSERT INTO episodes_fts(rowid, episode_id, summary, entities_joined)
                VALUES (new.rowid, new.episode_id, new.summary, new.entities_joined);
            END;

            CREATE TRIGGER IF NOT EXISTS episodes_ad AFTER DELETE ON episodes BEGIN
                INSERT INTO episodes_fts(episodes_fts, rowid, episode_id, summary, entities_joined)
                VALUES ('delete', old.rowid, old.episode_id, old.summary, old.entities_joined);
            END;

            CREATE TABLE IF NOT EXISTS semantic_triples (
                triple_id TEXT PRIMARY KEY,
                subject TEXT NOT NULL,
                predicate TEXT NOT NULL,
                object_value TEXT NOT NULL,
                owner_speaker_id TEXT NULL,
                visibility TEXT NOT NULL,
                confidence REAL NOT NULL,
                source_episode_id TEXT NULL,
                valid_from_utc TEXT NOT NULL,
                valid_until_utc TEXT NULL,
                embedding_blob BLOB NULL
            );

            CREATE INDEX IF NOT EXISTS idx_semantic_active
                ON semantic_triples(subject, predicate, valid_until_utc);

            CREATE TABLE IF NOT EXISTS procedural_skills (
                skill_id TEXT PRIMARY KEY,
                trigger_phrase TEXT NOT NULL,
                owner_speaker_id TEXT NULL,
                visibility TEXT NOT NULL,
                description TEXT NOT NULL,
                steps_joined TEXT NOT NULL,
                success_count INTEGER NOT NULL DEFAULT 0,
                updated_at_utc TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS prospective_intentions (
                intention_id TEXT PRIMARY KEY,
                target_speaker_id TEXT NULL,
                target_room TEXT NULL,
                trigger_kind TEXT NOT NULL,
                trigger_at_utc TEXT NULL,
                event_key TEXT NULL,
                message TEXT NOT NULL,
                completed INTEGER NOT NULL DEFAULT 0,
                created_at_utc TEXT NOT NULL
            );
            """;
        cmd.ExecuteNonQuery();
    }

    public static byte[]? EncodeVector(float[]? vector)
    {
        if (vector is null || vector.Length == 0)
        {
            return null;
        }

        return MemoryMarshal.AsBytes(vector.AsSpan()).ToArray();
    }

    public static float[]? DecodeVector(byte[]? blob)
    {
        if (blob is null || blob.Length == 0 || blob.Length % sizeof(float) != 0)
        {
            return null;
        }

        return MemoryMarshal.Cast<byte, float>(blob.AsSpan()).ToArray();
    }
}
