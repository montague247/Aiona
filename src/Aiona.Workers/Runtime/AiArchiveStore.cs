using System.Text;
using System.Text.Json;
using Aiona.Core.Config;
using Aiona.Workers.Contracts;
using Aiona.Workers.Json;
using Serilog;

namespace Aiona.Workers.Runtime;

/// <summary>Manages archived AI turn prompts, model metadata, tool calls, and TTS synthesis records.</summary>
public sealed class AiArchiveStore
{
    private static readonly string[] ArchiveSubdirectories = ["turns", "tts"];

    private readonly AiArchiveOptions _options;
    private readonly bool _isDevelopment;
    private readonly string _environmentName;
    private readonly ILogger _log = Log.ForContext<AiArchiveStore>();

    public string ResolvedDirectory { get; }
    public bool IsActive => _options.IsActive(_isDevelopment);
    public string EnvironmentName => _environmentName;

    public AiArchiveStore(
        AiArchiveOptions options,
        string repoRoot,
        string? environmentName = null,
        bool? isDevelopment = null)
    {
        _options = options;
        _environmentName = AionaEnvironment.GetEnvironmentName(environmentName);
        _isDevelopment = isDevelopment ?? AionaEnvironment.IsDevelopmentName(_environmentName);
        ResolvedDirectory = Path.IsPathRooted(options.ArchiveDirectory)
            ? options.ArchiveDirectory
            : Path.GetFullPath(Path.Combine(repoRoot, options.ArchiveDirectory));
    }

    public Task<AiArchiveRecord?> RecordTurnAsync(
        AiArchiveRecord draft,
        CancellationToken cancellationToken = default)
    {
        if (!IsActive || !_options.CaptureTurns)
        {
            return Task.FromResult<AiArchiveRecord?>(null);
        }

        var normalized = draft with
        {
            SystemPrompt = _options.IncludeSystemPrompt ? draft.SystemPrompt : null,
            ThinkingOutput = _options.IncludeThinking ? draft.ThinkingOutput : null,
        };

        return PersistAsync("turns", "ai", normalized, cancellationToken);
    }

    public Task<AiArchiveRecord?> RecordTtsAsync(
        AiArchiveRecord draft,
        CancellationToken cancellationToken = default)
    {
        if (!IsActive || !_options.CaptureTts)
        {
            return Task.FromResult<AiArchiveRecord?>(null);
        }

        return PersistAsync("tts", "tts", draft, cancellationToken);
    }

    public AiArchiveStatus GetStatus()
    {
        var entries = 0;
        long bytes = 0;

        foreach (var subdir in ArchiveSubdirectories)
        {
            var root = Path.Combine(ResolvedDirectory, subdir);
            if (!Directory.Exists(root))
            {
                continue;
            }

            foreach (var file in Directory.EnumerateFiles(root, "*", SearchOption.AllDirectories))
            {
                var info = new FileInfo(file);
                bytes += info.Length;
                if (file.EndsWith(".json", StringComparison.OrdinalIgnoreCase))
                {
                    entries++;
                }
            }
        }

        return new AiArchiveStatus(
            Active: IsActive,
            Environment: _environmentName,
            ConfiguredEnabled: _options.Enabled,
            ArchiveDirectory: ResolvedDirectory,
            CaptureTurns: _options.CaptureTurns,
            CaptureTts: _options.CaptureTts,
            IncludeSystemPrompt: _options.IncludeSystemPrompt,
            IncludeThinking: _options.IncludeThinking,
            MaxRetentionDays: _options.MaxRetentionDays,
            EntryCount: entries,
            TotalBytes: bytes);
    }

    public IReadOnlyList<AiArchiveRecord> ListRecent(int limit = 20)
    {
        if (limit <= 0)
        {
            return [];
        }

        var files = new List<string>();
        foreach (var subdir in ArchiveSubdirectories)
        {
            var root = Path.Combine(ResolvedDirectory, subdir);
            if (Directory.Exists(root))
            {
                files.AddRange(Directory.EnumerateFiles(root, "*.json", SearchOption.AllDirectories));
            }
        }

        var records = new List<AiArchiveRecord>();
        foreach (var path in files)
        {
            try
            {
                var json = File.ReadAllText(path, Encoding.UTF8);
                var rec = JsonSerializer.Deserialize(json, AionaWorkersJsonContext.Default.AiArchiveRecord);
                if (rec is not null)
                {
                    records.Add(rec);
                }
            }
            catch (Exception ex) when (ex is IOException or JsonException)
            {
                _log.Debug(ex, "Skipped unreadable AI archive metadata file {Path}", path);
            }
        }

        return records
            .OrderByDescending(static r => r.CapturedAtUtc)
            .Take(limit)
            .ToList();
    }

    private async Task<AiArchiveRecord?> PersistAsync(
        string subdir,
        string idPrefix,
        AiArchiveRecord draft,
        CancellationToken cancellationToken)
    {
        var utc = draft.CapturedAtUtc.ToUniversalTime();
        var dayDir = Path.Combine(ResolvedDirectory, subdir, utc.ToString("yyyy-MM-dd"));
        Directory.CreateDirectory(dayDir);

        var eventId = string.IsNullOrWhiteSpace(draft.EventId)
            ? $"{idPrefix}_{utc:yyyyMMddTHHmmss}Z_{Guid.NewGuid().ToString("N")[..8]}"
            : draft.EventId;
        var environment = string.IsNullOrWhiteSpace(draft.Environment)
            ? _environmentName
            : draft.Environment;

        var record = draft with
        {
            EventId = eventId,
            CapturedAtUtc = utc,
            Environment = environment,
        };

        var metaPath = Path.Combine(dayDir, $"{eventId}.json");
        var json = JsonSerializer.Serialize(record, AionaWorkersJsonContext.Default.AiArchiveRecord);
        await File.WriteAllTextAsync(metaPath, json + Environment.NewLine, Encoding.UTF8, cancellationToken)
            .ConfigureAwait(false);

        _log.Debug("Archived AI metadata {Kind} ({EventId}) to {MetaPath}", record.Kind, eventId, metaPath);
        return record;
    }
}
