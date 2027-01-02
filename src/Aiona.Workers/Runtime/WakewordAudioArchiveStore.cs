using System.Buffers.Binary;
using System.Text;
using System.Text.Json;
using Aiona.Core.Config;
using Aiona.Workers.Contracts;
using Aiona.Workers.Json;
using Serilog;

namespace Aiona.Workers.Runtime;

/// <summary>Manages archived matched wake-word, STT utterance, and TTS audio WAVs and metadata sidecars.</summary>
public sealed class WakewordAudioArchiveStore
{
    private static readonly string[] ArchiveSubdirectories = ["wakeword", "utterances", "tts"];

    private readonly AudioArchiveOptions _options;
    private readonly bool _isDevelopment;
    private readonly string _environmentName;
    private readonly ILogger _log = Log.ForContext<WakewordAudioArchiveStore>();

    public string ResolvedDirectory { get; }
    public bool IsActive => _options.IsActive(_isDevelopment);

    public WakewordAudioArchiveStore(
        AudioArchiveOptions options,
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

    public Task<AudioArchiveRecord?> RecordWakewordMatchAsync(
        WakewordDetectionEvent detection,
        BrainOptions brainOptions,
        string source,
        ReadOnlyMemory<short> pcm16Samples = default,
        int sampleRate = 16_000,
        string? speakerId = null,
        CancellationToken cancellationToken = default)
    {
        if (!IsActive || !_options.CaptureWakewordMatches)
        {
            return Task.FromResult<AudioArchiveRecord?>(null);
        }

        return PersistArchiveRecordAsync(
            existingMetadataPath: detection.MetadataArchivePath,
            subdir: "wakeword",
            idPrefix: "ww",
            kind: "wakeword",
            capturedAtUtc: detection.DetectedAtUtc,
            modelId: detection.ModelId,
            phrase: detection.Phrase,
            score: detection.Score,
            threshold: brainOptions.WakewordThreshold,
            debounceSeconds: brainOptions.WakewordDebounceSeconds,
            nodeId: detection.NodeId,
            room: detection.Room,
            source: source,
            pcm16Samples: pcm16Samples,
            sampleRate: sampleRate,
            speakerId: speakerId,
            transcript: null,
            language: null,
            cancellationToken: cancellationToken);
    }

    public Task<AudioArchiveRecord?> RecordUtteranceMatchAsync(
        SttTranscriptEvent transcript,
        BrainOptions brainOptions,
        string source,
        ReadOnlyMemory<short> pcm16Samples = default,
        int sampleRate = 16_000,
        CancellationToken cancellationToken = default)
    {
        if (!IsActive || !_options.CaptureUtterances)
        {
            return Task.FromResult<AudioArchiveRecord?>(null);
        }

        return PersistArchiveRecordAsync(
            existingMetadataPath: transcript.MetadataArchivePath,
            subdir: "utterances",
            idPrefix: "utt",
            kind: "utterance",
            capturedAtUtc: transcript.CapturedAtUtc,
            modelId: brainOptions.SttModel,
            phrase: transcript.Text,
            score: transcript.Speaker?.Confidence ?? 1.0,
            threshold: transcript.Speaker is not null ? brainOptions.SpeakerThreshold : 0.0,
            debounceSeconds: 0.0,
            nodeId: transcript.NodeId,
            room: transcript.Room,
            source: source,
            pcm16Samples: pcm16Samples,
            sampleRate: sampleRate,
            speakerId: transcript.Speaker?.SpeakerId,
            transcript: transcript.Text,
            language: transcript.DetectedLanguage,
            cancellationToken: cancellationToken);
    }

    public Task<AudioArchiveRecord?> RecordTtsAudioAsync(
        TtsSpeakRequest request,
        string resolvedVoice,
        string source,
        ReadOnlyMemory<short> pcm16Samples = default,
        int sampleRate = 24_000,
        string nodeId = "local",
        string room = "default",
        string? existingMetadataPath = null,
        CancellationToken cancellationToken = default)
    {
        if (!IsActive || !_options.CaptureTts)
        {
            return Task.FromResult<AudioArchiveRecord?>(null);
        }

        return PersistArchiveRecordAsync(
            existingMetadataPath: existingMetadataPath,
            subdir: "tts",
            idPrefix: "tts",
            kind: "tts",
            capturedAtUtc: DateTimeOffset.UtcNow,
            modelId: resolvedVoice,
            phrase: request.Text,
            score: 1.0,
            threshold: 0.0,
            debounceSeconds: 0.0,
            nodeId: nodeId,
            room: room,
            source: source,
            pcm16Samples: pcm16Samples,
            sampleRate: sampleRate,
            speakerId: null,
            transcript: request.Text,
            language: request.Language,
            cancellationToken: cancellationToken);
    }

    public AudioArchiveStatus GetStatus()
    {
        int entries = 0;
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

        return new AudioArchiveStatus(
            Active: IsActive,
            Environment: _environmentName,
            ConfiguredEnabled: _options.Enabled,
            ArchiveDirectory: ResolvedDirectory,
            CaptureWakewordMatches: _options.CaptureWakewordMatches,
            WakewordPreRollSeconds: _options.WakewordPreRollSeconds,
            EntryCount: entries,
            TotalBytes: bytes,
            CaptureUtterances: _options.CaptureUtterances,
            CaptureTts: _options.CaptureTts);
    }

    public IReadOnlyList<AudioArchiveRecord> ListRecent(int limit = 20)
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

        var records = new List<AudioArchiveRecord>();
        foreach (var path in files)
        {
            try
            {
                var json = File.ReadAllText(path, Encoding.UTF8);
                var rec = JsonSerializer.Deserialize(json, AionaWorkersJsonContext.Default.AudioArchiveRecord);
                if (rec is not null)
                {
                    records.Add(rec);
                }
            }
            catch (Exception ex) when (ex is IOException or JsonException)
            {
                _log.Debug(ex, "Skipped unreadable audio archive metadata file {Path}", path);
            }
        }

        return records
            .OrderByDescending(static r => r.CapturedAtUtc)
            .Take(limit)
            .ToList();
    }

    private async Task<AudioArchiveRecord?> PersistArchiveRecordAsync(
        string? existingMetadataPath,
        string subdir,
        string idPrefix,
        string kind,
        DateTimeOffset capturedAtUtc,
        string modelId,
        string phrase,
        double score,
        double threshold,
        double debounceSeconds,
        string nodeId,
        string room,
        string source,
        ReadOnlyMemory<short> pcm16Samples,
        int sampleRate,
        string? speakerId,
        string? transcript,
        string? language,
        CancellationToken cancellationToken)
    {
        if (!string.IsNullOrWhiteSpace(existingMetadataPath) && File.Exists(existingMetadataPath))
        {
            await using var existingStream = File.OpenRead(existingMetadataPath);
            return await JsonSerializer.DeserializeAsync(
                existingStream,
                AionaWorkersJsonContext.Default.AudioArchiveRecord,
                cancellationToken);
        }

        var utc = capturedAtUtc.ToUniversalTime();
        var dayDir = Path.Combine(ResolvedDirectory, subdir, utc.ToString("yyyy-MM-dd"));
        Directory.CreateDirectory(dayDir);

        var eventId = $"{idPrefix}_{utc:yyyyMMddTHHmmss}Z_{Guid.NewGuid().ToString("N")[..8]}";
        string? audioFileName = null;
        double? durationSeconds = null;
        int? numSamples = null;
        double? rmsDbfs = null;
        double? peakDbfs = null;

        if (!pcm16Samples.IsEmpty)
        {
            audioFileName = $"{eventId}.wav";
            var wavPath = Path.Combine(dayDir, audioFileName);
            PcmWavEncoder.WritePcm16MonoWavFile(wavPath, pcm16Samples.Span, sampleRate);
            numSamples = pcm16Samples.Length;
            durationSeconds = Math.Round((double)pcm16Samples.Length / Math.Max(1, sampleRate), 4);
            (rmsDbfs, peakDbfs) = ComputeLevelStats(pcm16Samples.Span);
        }

        var record = new AudioArchiveRecord(
            EventId: eventId,
            Kind: kind,
            CapturedAtUtc: utc,
            ModelId: modelId,
            Phrase: phrase,
            Score: Math.Round(score, 4),
            Threshold: Math.Round(threshold, 4),
            DebounceSeconds: Math.Round(debounceSeconds, 4),
            NodeId: nodeId,
            Room: room,
            Environment: _environmentName,
            Source: source,
            AudioFile: audioFileName,
            SampleRate: pcm16Samples.IsEmpty ? null : sampleRate,
            Channels: pcm16Samples.IsEmpty ? null : 1,
            SampleWidthBytes: pcm16Samples.IsEmpty ? null : 2,
            NumSamples: numSamples,
            DurationSeconds: durationSeconds,
            RmsDbfs: rmsDbfs,
            PeakDbfs: peakDbfs,
            SpeakerId: speakerId,
            Transcript: transcript,
            Language: language);

        var metaPath = Path.Combine(dayDir, $"{eventId}.json");
        var json = JsonSerializer.Serialize(record, AionaWorkersJsonContext.Default.AudioArchiveRecord);
        await File.WriteAllTextAsync(metaPath, json + Environment.NewLine, Encoding.UTF8, cancellationToken);

        _log.Debug("Archived {Kind} match {EventId} ({Source}) to {MetaPath}", kind, eventId, source, metaPath);
        return record;
    }

    private static (double RmsDbfs, double PeakDbfs) ComputeLevelStats(ReadOnlySpan<short> samples)
    {
        if (samples.IsEmpty)
        {
            return (-120.0, -120.0);
        }

        double sumSq = 0;
        double maxAbs = 0;
        for (var i = 0; i < samples.Length; i++)
        {
            var norm = samples[i] / 32768.0;
            sumSq += norm * norm;
            var abs = Math.Abs(norm);
            if (abs > maxAbs)
            {
                maxAbs = abs;
            }
        }

        var rms = Math.Sqrt(sumSq / samples.Length);
        var rmsDb = Math.Round(20.0 * Math.Log10(Math.Max(rms, 1e-6)), 2);
        var peakDb = Math.Round(20.0 * Math.Log10(Math.Max(maxAbs, 1e-6)), 2);
        return (rmsDb, peakDb);
    }
}
