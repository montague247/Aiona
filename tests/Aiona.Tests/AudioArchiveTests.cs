using System.Buffers.Binary;
using System.Text;
using System.Text.Json;
using Aiona.Core.Config;
using Aiona.Core.Json;
using Aiona.Workers.Contracts;
using Aiona.Workers.Runtime;

namespace Aiona.Tests;

public sealed class AudioArchiveTests
{
    [Fact]
    public void AudioArchiveOptions_DefaultsToActiveInDevelopmentOnly()
    {
        var defaults = new AudioArchiveOptions();
        Assert.True(defaults.IsActive(isDevelopmentEnvironment: true));
        Assert.False(defaults.IsActive(isDevelopmentEnvironment: false));

        var forcedOn = new AudioArchiveOptions(Enabled: true);
        Assert.True(forcedOn.IsActive(isDevelopmentEnvironment: false));

        var forcedOff = new AudioArchiveOptions(Enabled: false);
        Assert.False(forcedOff.IsActive(isDevelopmentEnvironment: true));

        Assert.True(AionaEnvironment.IsDevelopmentName("Development"));
        Assert.True(AionaEnvironment.IsDevelopmentName("dev"));
        Assert.False(AionaEnvironment.IsDevelopmentName("Production"));
        Assert.False(AionaEnvironment.IsDevelopmentName(null));
    }

    [Fact]
    public void BrainOptions_DeserializesSnakeCaseAudioArchiveConfig()
    {
        const string json = """
        {
          "audio_archive": {
            "enabled": true,
            "archive_dir": "custom/archive",
            "capture_wakeword_matches": false,
            "capture_utterances": true,
            "capture_tts": false,
            "wakeword_pre_roll_seconds": 3.5,
            "max_retention_days": 14
          }
        }
        """;

        var parsed = JsonSerializer.Deserialize(json, AionaCoreJsonContext.Default.BrainOptions);
        Assert.NotNull(parsed);
        Assert.NotNull(parsed!.AudioArchive);
        Assert.True(parsed.AudioArchive!.Enabled);
        Assert.Equal("custom/archive", parsed.AudioArchive.ArchiveDirectory);
        Assert.False(parsed.AudioArchive.CaptureWakewordMatches);
        Assert.True(parsed.AudioArchive.CaptureUtterances);
        Assert.False(parsed.AudioArchive.CaptureTts);
        Assert.Equal(3.5, parsed.AudioArchive.WakewordPreRollSeconds, precision: 2);
        Assert.Equal(14, parsed.AudioArchive.MaxRetentionDays);
    }

    [Fact]
    public async Task WakewordAudioArchiveStore_ArchivesOnlyWhenActive_AndWritesValidWavAndMetadata()
    {
        var tmp = Path.Combine(Path.GetTempPath(), $"aiona_arch_{Guid.NewGuid():N}");
        Directory.CreateDirectory(tmp);
        try
        {
            var brainOpts = new BrainOptions(WakewordThreshold: 0.5, WakewordDebounceSeconds: 2.0);
            var detection = new WakewordDetectionEvent("aiona", "aiona", 0.9412, "desk", "studio", DateTimeOffset.UtcNow);

            var prodStore = new WakewordAudioArchiveStore(
                new AudioArchiveOptions(Enabled: null, ArchiveDirectory: "archive"),
                tmp,
                environmentName: "Production",
                isDevelopment: false);
            Assert.False(prodStore.IsActive);
            Assert.Null(await prodStore.RecordWakewordMatchAsync(detection, brainOpts, "unit_test", new short[] { 100, -100 }));
            Assert.False(Directory.Exists(prodStore.ResolvedDirectory));

            var devStore = new WakewordAudioArchiveStore(
                new AudioArchiveOptions(Enabled: null, ArchiveDirectory: "archive"),
                tmp,
                environmentName: "Development",
                isDevelopment: true);
            Assert.True(devStore.IsActive);

            var samples = new short[] { 1000, -1000, 2000, -2000 };
            var recorded = await devStore.RecordWakewordMatchAsync(
                detection,
                brainOpts,
                source: "unit_test",
                pcm16Samples: samples,
                sampleRate: 16_000,
                speakerId: "dirk");

            Assert.NotNull(recorded);
            Assert.Equal("wakeword", recorded!.Kind);
            Assert.Equal("aiona", recorded.ModelId);
            Assert.Equal("dirk", recorded.SpeakerId);
            Assert.Equal(4, recorded.NumSamples);
            Assert.False(string.IsNullOrWhiteSpace(recorded.AudioFile));

            var dayDir = Path.Combine(devStore.ResolvedDirectory, "wakeword", detection.DetectedAtUtc.ToUniversalTime().ToString("yyyy-MM-dd"));
            var wavPath = Path.Combine(dayDir, recorded.AudioFile!);
            var metaPath = Path.Combine(dayDir, $"{recorded.EventId}.json");
            Assert.True(File.Exists(wavPath));
            Assert.True(File.Exists(metaPath));

            var wavBytes = await File.ReadAllBytesAsync(wavPath);
            Assert.Equal(44 + samples.Length * 2, wavBytes.Length);
            Assert.Equal("RIFF", Encoding.ASCII.GetString(wavBytes, 0, 4));
            Assert.Equal("WAVE", Encoding.ASCII.GetString(wavBytes, 8, 4));
            Assert.Equal((short)1, BinaryPrimitives.ReadInt16LittleEndian(wavBytes.AsSpan(22, 2)));
            Assert.Equal(16_000, BinaryPrimitives.ReadInt32LittleEndian(wavBytes.AsSpan(24, 4)));

            var status = devStore.GetStatus();
            Assert.True(status.Active);
            Assert.Equal(1, status.EntryCount);
            Assert.True(status.TotalBytes > 44);

            var recent = devStore.ListRecent(10);
            Assert.Single(recent);
            Assert.Equal(recorded.EventId, recent[0].EventId);

            // Reusing an existing metadata file avoids writing duplicate records.
            var reused = await devStore.RecordWakewordMatchAsync(
                detection with { MetadataArchivePath = metaPath, AudioArchivePath = wavPath },
                brainOpts,
                source: "wakeword_worker");
            Assert.NotNull(reused);
            Assert.Equal(recorded.EventId, reused!.EventId);
            Assert.Equal(1, devStore.GetStatus().EntryCount);
        }
        finally
        {
            Directory.Delete(tmp, recursive: true);
        }
    }

    [Fact]
    public void WakewordWorkerProtocolParser_PreservesArchivePaths()
    {
        const string line =
            """{"type":"wakeword_detected","model_id":"aiona","phrase":"aiona","score":0.95,"node_id":"local","room":"default","audio_archive_path":"/tmp/ww.wav","meta_archive_path":"/tmp/ww.json"}""";

        var parsed = WakewordWorkerProtocolParser.TryParseLine(line);
        Assert.True(WakewordWorkerProtocolParser.TryToDetectionEvent(parsed, "aiona", "local", "default", out var evt));
        Assert.NotNull(evt);
        Assert.Equal("/tmp/ww.wav", evt!.AudioArchivePath);
        Assert.Equal("/tmp/ww.json", evt.MetadataArchivePath);
    }

    [Fact]
    public async Task WakewordAudioArchiveStore_RecordsTtsAudioAndMetadataUnderTtsSubdirectory()
    {
        var tmp = Path.Combine(Path.GetTempPath(), $"aiona_tts_arch_{Guid.NewGuid():N}");
        Directory.CreateDirectory(tmp);
        try
        {
            var store = new WakewordAudioArchiveStore(
                new AudioArchiveOptions(Enabled: true, ArchiveDirectory: "archive"),
                tmp,
                environmentName: "Development",
                isDevelopment: true);

            var ttsRequest = new TtsSpeakRequest("turn_tts_arch", "Hallo Aiona.", "chatterbox-v3:de", "de");
            var samples = new short[] { 1200, -1200, 2400, -2400, 600, -600 };

            var record = await store.RecordTtsAudioAsync(
                ttsRequest,
                resolvedVoice: "chatterbox-v3:de",
                source: "tts_worker",
                pcm16Samples: samples,
                sampleRate: 24_000,
                nodeId: "desk",
                room: "office");

            Assert.NotNull(record);
            Assert.Equal("tts", record!.Kind);
            Assert.Equal("chatterbox-v3:de", record.ModelId);
            Assert.Equal("Hallo Aiona.", record.Transcript);
            Assert.Equal("de", record.Language);
            Assert.Equal(24_000, record.SampleRate);
            Assert.Equal(samples.Length, record.NumSamples);

            var dayDir = Path.Combine(store.ResolvedDirectory, "tts", record.CapturedAtUtc.ToUniversalTime().ToString("yyyy-MM-dd"));
            Assert.True(File.Exists(Path.Combine(dayDir, record.AudioFile!)));
            Assert.True(File.Exists(Path.Combine(dayDir, $"{record.EventId}.json")));

            var status = store.GetStatus();
            Assert.True(status.CaptureTts);
            Assert.Equal(1, status.EntryCount);

            var recent = store.ListRecent(10);
            Assert.Single(recent);
            Assert.Equal("tts", recent[0].Kind);
        }
        finally
        {
            Directory.Delete(tmp, recursive: true);
        }
    }
}
