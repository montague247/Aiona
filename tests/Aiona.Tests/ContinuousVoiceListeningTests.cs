using System.Text;
using Aiona.Brain.Orchestration;
using Aiona.Core.Config;
using Aiona.Core.Domain;
using Aiona.Core.Json;
using Aiona.Llm.Routing;
using Aiona.Memory.Services;
using Aiona.Memory.Sqlite;
using Aiona.Memory.Stores;
using Aiona.Tools.Policy;
using Aiona.Tools.Registry;
using Aiona.Workers.Contracts;
using Aiona.Workers.Runtime;

namespace Aiona.Tests;

public sealed class ContinuousVoiceListeningTests
{
    private static string FindAiRegistryPath()
    {
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        for (var i = 0; i < 8 && dir is not null; i++)
        {
            var candidate = Path.Combine(dir.FullName, "config", "ai_registry.json");
            if (File.Exists(candidate)) return candidate;
            dir = dir.Parent;
        }

        throw new FileNotFoundException("Could not locate config/ai_registry.json from test output directory.");
    }

    [Fact]
    public void WakewordWorkerProtocolParser_ParsesTranscriptSpeechAndModeEvents()
    {
        const string sttLine =
            """{"type":"stt_transcript","text":"How is the weather tomorrow?","detected_language":"en","duration_ms":1420,"inference_ms":210,"node_id":"desk","room":"studio","speaker_id":"spk_dirk_01","speaker_name":"Dirk","speaker_confidence":0.86,"speaker_margin":0.22,"speaker_verified":true,"audio_archive_path":"/tmp/utt.wav","meta_archive_path":"/tmp/utt.json"}""";

        var parsed = WakewordWorkerProtocolParser.TryParseLine(sttLine);
        Assert.True(WakewordWorkerProtocolParser.TryToVoiceEvent(parsed, "aiona", "local", "default", out var voiceEvent));
        Assert.NotNull(voiceEvent);
        Assert.Equal(VoiceListenerEventKind.TranscriptReceived, voiceEvent!.Kind);
        Assert.NotNull(voiceEvent.Transcript);
        Assert.Equal("How is the weather tomorrow?", voiceEvent.Transcript!.Text);
        Assert.Equal("en", voiceEvent.Transcript.DetectedLanguage);
        Assert.Equal(1420, voiceEvent.Transcript.DurationMs);
        Assert.Equal(210, voiceEvent.Transcript.InferenceMs);
        Assert.NotNull(voiceEvent.Transcript.Speaker);
        Assert.Equal("spk_dirk_01", voiceEvent.Transcript.Speaker!.SpeakerId);
        Assert.True(voiceEvent.Transcript.Speaker.IsVerified);
        Assert.Equal("/tmp/utt.wav", voiceEvent.Transcript.AudioArchivePath);

        var speechLine = WakewordWorkerProtocolParser.TryParseLine("""{"type":"speech_activity"}""");
        Assert.True(WakewordWorkerProtocolParser.TryToVoiceEvent(speechLine, "aiona", "local", "default", out var speechEvt));
        Assert.Equal(VoiceListenerEventKind.SpeechActivity, speechEvt!.Kind);

        var modeLine = WakewordWorkerProtocolParser.TryParseLine("""{"type":"mode_changed","mode":"standby","reason":"60s inactivity timeout"}""");
        Assert.True(WakewordWorkerProtocolParser.TryToVoiceEvent(modeLine, "aiona", "local", "default", out var modeEvt));
        Assert.Equal(VoiceListenerEventKind.ModeChanged, modeEvt!.Kind);
        Assert.Equal("standby", modeEvt.Mode);
    }

    [Fact]
    public async Task BrainEngine_ProcessesContinuousVoiceTurns_RefreshesTimeout_AndReturnsToStandby()
    {
        var tmp = Path.Combine(Path.GetTempPath(), $"aiona_voice_{Guid.NewGuid():N}");
        Directory.CreateDirectory(tmp);
        try
        {
            using var db = new SqliteMemoryDatabase(":memory:");
            db.InitializeSchema();
            var ep = new SqliteEpisodicMemoryStore(db);
            var sem = new SqliteSemanticMemoryStore(db);
            var proc = new SqliteProceduralMemoryStore(db);
            var prosp = new SqliteProspectiveMemoryStore(db);
            var working = new InMemoryWorkingMemoryStore();
            var retriever = new HybridMemoryRetriever(ep, sem, proc, prosp);
            var consolidator = new SessionMemoryConsolidator(working, ep);
            var tools = new AionaToolRegistry(new SpeakerToolPolicyEvaluator());
            var registry = AiRegistryLoader.LoadFromFile(FindAiRegistryPath());
            var llm = new FakeStreamingLlm();

            var brainOptions = new BrainOptions(InactivityTimeoutSeconds: 60.0, StartInStandby: true);
            await using var brain = new AionaBrainEngine(
                brainOptions,
                llm,
                new RegistryLlmRouter(registry),
                new InMemorySensoryBuffer(),
                working,
                retriever,
                consolidator,
                tools,
                new InMemoryTtsWorker());

            var archiveStore = new WakewordAudioArchiveStore(
                new AudioArchiveOptions(Enabled: true, ArchiveDirectory: "archive"),
                tmp,
                environmentName: "Development",
                isDevelopment: true);

            await using var worker = new InMemoryWakewordWorker("aiona");

            // 1. Transcript emitted while still in Standby is ignored cleanly.
            Assert.Null(await brain.SubmitVoiceTranscriptAsync("Ignored before wakeword"));
            Assert.Equal(0, llm.CallCount);

            // 2. Wakeword activates ActiveListening with speaker attribution.
            var dirk = new SpeakerIdentity("spk_dirk_01", "Dirk", 0.89, 0.25, SpeakerTrustLevel.Verified, DateTimeOffset.UtcNow);
            await brain.HandleWakewordAsync("aiona", "aiona", 0.96, speaker: dirk);
            await worker.SetListeningModeAsync(BrainMode.ActiveListening);
            Assert.Equal(BrainMode.ActiveListening, brain.GetSnapshot().Mode);
            Assert.Equal(BrainMode.ActiveListening, worker.ListeningMode);

            // 3. Spoken utterances continue while active, switching speaker and archiving WAV+metadata.
            var anna = new SpeakerIdentity("spk_anna_02", "Anna", 0.84, 0.14, SpeakerTrustLevel.Verified, DateTimeOffset.UtcNow);
            var sttEvt = new SttTranscriptEvent(
                Text: "Hey Aiona, what is the weather tomorrow?",
                DetectedLanguage: "en",
                DurationMs: 1200,
                InferenceMs: 180,
                NodeId: "desk",
                Room: "studio",
                CapturedAtUtc: DateTimeOffset.UtcNow,
                Speaker: anna);
            var archivedUtt = await archiveStore.RecordUtteranceMatchAsync(
                sttEvt,
                brainOptions,
                source: "unit_test",
                pcm16Samples: new short[] { 500, -500, 1000, -1000 });
            Assert.NotNull(archivedUtt);
            Assert.Equal("utterance", archivedUtt!.Kind);
            Assert.Equal("spk_anna_02", archivedUtt.SpeakerId);
            Assert.Equal("Hey Aiona, what is the weather tomorrow?", archivedUtt.Transcript);
            Assert.Equal("en", archivedUtt.Language);

            var turnResp = await brain.SubmitVoiceTranscriptAsync(sttEvt.Text, sttEvt.DetectedLanguage, sttEvt.Speaker, sttEvt.NodeId, sttEvt.Room);
            Assert.NotNull(turnResp);
            Assert.Equal(1, llm.CallCount);
            Assert.Equal("spk_anna_02", brain.GetSnapshot().CurrentSpeaker.SpeakerId);
            Assert.DoesNotContain("Aiona", llm.LastUserMessage ?? string.Empty, StringComparison.OrdinalIgnoreCase);

            // 4. TouchActivity resets inactivity clock, then expiry transitions back to Standby.
            brain.TouchActivity("speech");
            Assert.False(await brain.CheckInactivityTimeoutAsync(DateTimeOffset.UtcNow.AddSeconds(5)));

            var timedOut = await brain.CheckInactivityTimeoutAsync(DateTimeOffset.UtcNow.AddSeconds(65));
            Assert.True(timedOut);
            await worker.SetListeningModeAsync(BrainMode.Standby);
            Assert.Equal(BrainMode.Standby, brain.GetSnapshot().Mode);
            Assert.Equal(BrainMode.Standby, worker.ListeningMode);
            Assert.Equal(1, archiveStore.GetStatus().EntryCount);
        }
        finally
        {
            Directory.Delete(tmp, recursive: true);
        }
    }
}
