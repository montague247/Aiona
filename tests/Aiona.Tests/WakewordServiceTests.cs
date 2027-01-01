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

public sealed class WakewordServiceTests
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
    public void WakewordWorkerProtocolParser_ParsesDetectionAndLifecycleMessages()
    {
        const string detectionLine =
            """{"type":"wakeword_detected","model_id":"aiona","phrase":"aiona","score":0.9412,"node_id":"desk","room":"studio","detected_at_utc":"2027-01-01T12:00:00+00:00","speaker_id":"dirk","speaker_name":"Dirk","speaker_confidence":0.87,"speaker_margin":0.14,"speaker_verified":true}""";
        var parsed = WakewordWorkerProtocolParser.TryParseLine(detectionLine);
        Assert.NotNull(parsed);
        Assert.True(WakewordWorkerProtocolParser.TryToDetectionEvent(parsed, "fallback", "local", "default", out var detection));
        Assert.NotNull(detection);
        Assert.Equal("aiona", detection!.ModelId);
        Assert.Equal("aiona", detection.Phrase);
        Assert.Equal(0.9412, detection.Score, precision: 4);
        Assert.Equal("desk", detection.NodeId);
        Assert.Equal("studio", detection.Room);
        Assert.NotNull(detection.Speaker);
        Assert.Equal("dirk", detection.Speaker!.SpeakerId);
        Assert.Equal("Dirk", detection.Speaker.DisplayName);
        Assert.Equal(0.87, detection.Speaker.Confidence, precision: 2);
        Assert.Equal(SpeakerTrustLevel.Verified, detection.Speaker.TrustLevel);

        const string readyLine = """{"type":"ready","model_id":"aiona","phrase":"aiona"}""";
        var readyMsg = WakewordWorkerProtocolParser.TryParseLine(readyLine);
        Assert.NotNull(readyMsg);
        Assert.Equal("ready", readyMsg!.Type);
        Assert.False(WakewordWorkerProtocolParser.TryToDetectionEvent(readyMsg, "aiona", "local", "default", out _));

        Assert.Null(WakewordWorkerProtocolParser.TryParseLine("non-json diagnostic output"));
        Assert.Null(WakewordWorkerProtocolParser.TryParseLine("{broken json"));
    }

    [Fact]
    public async Task InMemoryWakewordWorker_StreamsActivations_AndSupportsResetAndModelReload()
    {
        await using var worker = new InMemoryWakewordWorker("aiona");
        await worker.LoadModelAsync("hey_jarvis");
        Assert.Equal("hey_jarvis", worker.ActiveModel);

        await worker.TriggerAsync(new WakewordDetectionEvent("hey_jarvis", "hey jarvis", 0.88, "local", "default", DateTimeOffset.UtcNow));
        await worker.ResetAsync();

        var expected = new WakewordDetectionEvent("hey_jarvis", "hey jarvis", 0.93, "node-1", "office", DateTimeOffset.UtcNow);
        await worker.TriggerAsync(expected);

        using var cts = new CancellationTokenSource(TimeSpan.FromSeconds(5));
        await using var enumerator = worker.StreamActivationsAsync(cts.Token).GetAsyncEnumerator(cts.Token);
        Assert.True(await enumerator.MoveNextAsync());
        Assert.Equal("node-1", enumerator.Current.NodeId);
        Assert.Equal(0.93, enumerator.Current.Score, precision: 2);
    }

    [Fact]
    public async Task WakewordActivationStream_TransitionsBrainFromStandbyToActiveListening()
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

        await using var brain = new AionaBrainEngine(
            new BrainOptions(StartInStandby: true),
            new FakeStreamingLlm(),
            new RegistryLlmRouter(registry),
            new InMemorySensoryBuffer(),
            working,
            retriever,
            consolidator,
            tools,
            new InMemoryTtsWorker());

        Assert.Equal(BrainMode.Standby, brain.GetSnapshot().Mode);

        await using var worker = new InMemoryWakewordWorker("aiona");
        using var cts = new CancellationTokenSource(TimeSpan.FromSeconds(5));

        var consumer = Task.Run(async () =>
        {
            await foreach (var evt in worker.StreamActivationsAsync(cts.Token))
            {
                await brain.HandleWakewordAsync(evt.ModelId, evt.Phrase, evt.Score, evt.NodeId, evt.Room, speaker: evt.Speaker, cancellationToken: cts.Token);
                break;
            }
        }, cts.Token);

        var dirk = new SpeakerIdentity("dirk", "Dirk", 0.89, 0.16, SpeakerTrustLevel.Verified, DateTimeOffset.UtcNow);
        await worker.TriggerAsync(new WakewordDetectionEvent("aiona", "aiona", 0.96, "desk", "studio", DateTimeOffset.UtcNow, Speaker: dirk));
        await consumer;

        var snapshot = brain.GetSnapshot();
        Assert.Equal(BrainMode.ActiveListening, snapshot.Mode);
        Assert.Equal(ActivityPhase.Listening, snapshot.Phase);
        Assert.Equal("dirk", snapshot.CurrentSpeaker.SpeakerId);
        Assert.True(snapshot.CurrentSpeaker.IsVerified);
        Assert.True(brain.StateStream.TryRead(out var streamed));
        Assert.Equal(BrainMode.ActiveListening, streamed!.Mode);
        Assert.Equal("dirk", streamed.CurrentSpeaker.SpeakerId);
    }

    [Fact]
    public void WorkerSupervisor_ReportsWakewordStatus_ThreadSafely()
    {
        var supervisor = new CrossPlatformWorkerSupervisor();
        var workers = supervisor.DiscoverDefaultWorkers(Environment.CurrentDirectory);
        Assert.Contains(workers, w => w.Name == "wakeword" && w.PythonModule == "wakeword");

        supervisor.ReportStatus("wakeword", WorkerState.Healthy, "Listening for 'aiona'");
        var status = Assert.Single(supervisor.GetStatuses(), s => s.Name == "wakeword");
        Assert.Equal(WorkerState.Healthy, status.State);
        Assert.Equal("Listening for 'aiona'", status.Message);
    }
}
