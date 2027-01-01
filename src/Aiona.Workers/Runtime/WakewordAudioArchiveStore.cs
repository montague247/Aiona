using System.Buffers.Binary;
using System.Text;
using System.Text.Json;
using Aiona.Core.Config;
using Aiona.Workers.Contracts;
using Aiona.Workers.Json;
using Serilog;

namespace Aiona.Workers.Runtime;

/// <summary>Manages archived matched wake-word audio WAVs and metadata sidecars.</summary>
public sealed class WakewordAudioArchiveStore
{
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

    public async Task<AudioArchiveRecord?> RecordWakewordMatchAsync(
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
            return null;
        }

        if (!string.IsNullOrWhiteSpace(detection.MetadataArchivePath) && File.Exists(detection.MetadataArchivePath))
        {
            await using var existingStream = File.OpenRead(detection.MetadataArchivePath);
            return await JsonSerializer.DeserializeAsync(
                existingStream,
                AionaWorkersJsonContext.Default.AudioArchiveRecord,
                cancellationToken);
        }

        var utc = detection.DetectedAtUtc.ToUniversalTime();
        var dayDir = Path.Combine(ResolvedDirectory, "wakeword", utc.ToString("yyyy-MM-dd"));
        Directory.CreateDirectory(dayDir);

        var eventId = $"ww_{utc:yyyyMMddTHHmmss}Z_{Guid.NewGuid().ToString("N")[..8]}";
        string? audioFileName = null;
        double? durationSeconds = null;
        int? numSamples = null;
        double? rmsDbfs = null;
        double? peakDbfs = null;

        if (!pcm16Samples.IsEmpty)
        {
            audioFileName = $"{eventId}.wav";
            var wavPath = Path.Combine(dayDir, audioFileName);
            WritePcm16MonoWav(wavPath, pcm16Samples.Span, sampleRate);
            numSamples = pcm16Samples.Length;
            durationSeconds = Math.Round((double)pcm16Samples.Length / Math.Max(1, sampleRate), 4);
            (rmsDbfs, peakDbfs) = ComputeLevelStats(pcm16Samples.Span);
        }

        var record = new AudioArchiveRecord(
            EventId: eventId,
            Kind: "wakeword",
            CapturedAtUtc: utc,
            ModelId: detection.ModelId,
            Phrase: detection.Phrase,
            Score: Math.Round(detection.Score, 4),
            Threshold: Math.Round(brainOptions.WakewordThreshold, 4),
            DebounceSeconds: Math.Round(brainOptions.WakewordDebounceSeconds, 4),
            NodeId: detection.NodeId,
            Room: detection.Room,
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
            SpeakerId: speakerId);

        var metaPath = Path.Combine(dayDir, $"{eventId}.json");
        var json = JsonSerializer.Serialize(record, AionaWorkersJsonContext.Default.AudioArchiveRecord);
        await File.WriteAllTextAsync(metaPath, json + Environment.NewLine, Encoding.UTF8, cancellationToken);

        _log.Debug("Archived wakeword match {EventId} ({Source}) to {MetaPath}", eventId, source, metaPath);
        return record;
    }

    public AudioArchiveStatus GetStatus()
    {
        var wakewordRoot = Path.Combine(ResolvedDirectory, "wakeword");
        int entries = 0;
        long bytes = 0;

        if (Directory.Exists(wakewordRoot))
        {
            foreach (var file in Directory.EnumerateFiles(wakewordRoot, "*", SearchOption.AllDirectories))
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
            TotalBytes: bytes);
    }

    public IReadOnlyList<AudioArchiveRecord> ListRecent(int limit = 20)
    {
        var wakewordRoot = Path.Combine(ResolvedDirectory, "wakeword");
        if (!Directory.Exists(wakewordRoot) || limit <= 0)
        {
            return [];
        }

        var records = new List<AudioArchiveRecord>();
        foreach (var path in Directory.EnumerateFiles(wakewordRoot, "*.json", SearchOption.AllDirectories)
                     .OrderByDescending(static p => p, StringComparer.Ordinal))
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

            if (records.Count >= limit)
            {
                break;
            }
        }

        return records;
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

    private static void WritePcm16MonoWav(string path, ReadOnlySpan<short> samples, int sampleRate)
    {
        const short channels = 1;
        const short bitsPerSample = 16;
        const short blockAlign = channels * (bitsPerSample / 8);
        var byteRate = sampleRate * blockAlign;
        var dataSize = samples.Length * sizeof(short);

        Span<byte> header = stackalloc byte[44];
        Encoding.ASCII.GetBytes("RIFF", header[..4]);
        BinaryPrimitives.WriteInt32LittleEndian(header[4..8], 36 + dataSize);
        Encoding.ASCII.GetBytes("WAVE", header[8..12]);
        Encoding.ASCII.GetBytes("fmt ", header[12..16]);
        BinaryPrimitives.WriteInt32LittleEndian(header[16..20], 16);
        BinaryPrimitives.WriteInt16LittleEndian(header[20..22], 1);
        BinaryPrimitives.WriteInt16LittleEndian(header[22..24], channels);
        BinaryPrimitives.WriteInt32LittleEndian(header[24..28], sampleRate);
        BinaryPrimitives.WriteInt32LittleEndian(header[28..32], byteRate);
        BinaryPrimitives.WriteInt16LittleEndian(header[32..34], blockAlign);
        BinaryPrimitives.WriteInt16LittleEndian(header[34..36], bitsPerSample);
        Encoding.ASCII.GetBytes("data", header[36..40]);
        BinaryPrimitives.WriteInt32LittleEndian(header[40..44], dataSize);

        using var fs = File.Create(path);
        fs.Write(header);

        Span<byte> sampleBuf = stackalloc byte[2];
        for (var i = 0; i < samples.Length; i++)
        {
            BinaryPrimitives.WriteInt16LittleEndian(sampleBuf, samples[i]);
            fs.Write(sampleBuf);
        }
    }
}
