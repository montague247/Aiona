using System.Runtime.CompilerServices;
using Aiona.Brain.Orchestration;
using Aiona.Core.Config;
using Aiona.Core.Domain;
using Aiona.Core.Json;
using Aiona.Core.Platform;
using Aiona.Llm.Clients;
using Aiona.Llm.Pipeline;
using Aiona.Llm.Routing;
using Aiona.Memory.Abstractions;
using Aiona.Memory.Services;
using Aiona.Memory.Sqlite;
using Aiona.Memory.Stores;
using Aiona.Tools.Abstractions;
using Aiona.Tools.Builtins;
using Aiona.Tools.Policy;
using Aiona.Tools.Registry;
using Aiona.Workers.Runtime;

namespace Aiona.Tests;

public sealed class TargetArchitectureTests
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

    private static (SqliteMemoryDatabase Db, IEpisodicMemoryStore Ep, ISemanticMemoryStore Sem, IProceduralMemoryStore Proc, IProspectiveMemoryStore Prosp)
        CreateTempSqliteStores(string tempDir)
    {
        var dbPath = Path.Combine(tempDir, "memory.db");
        var db = new SqliteMemoryDatabase(dbPath);
        db.InitializeSchema();
        return (
            db,
            new SqliteEpisodicMemoryStore(db),
            new SqliteSemanticMemoryStore(db),
            new SqliteProceduralMemoryStore(db),
            new SqliteProspectiveMemoryStore(db));
    }

    [Fact]
    public void AiRegistry_LoadsWithAotJsonContext_AndEnforcesPrivacyRoutes()
    {
        var registry = AiRegistryLoader.LoadFromFile(FindAiRegistryPath());
        Assert.NotEmpty(registry.Providers);
        Assert.NotEmpty(registry.Models);
        Assert.True(registry.RoutingProfiles.ContainsKey("chat"));

        // Every provider must have at least one registered model and unique (provider, model) pairs.
        var modelsByProvider = registry.Models
            .GroupBy(m => m.Provider, StringComparer.OrdinalIgnoreCase)
            .ToDictionary(g => g.Key, g => g.ToList(), StringComparer.OrdinalIgnoreCase);
        foreach (var provider in registry.Providers)
        {
            Assert.True(modelsByProvider.TryGetValue(provider.Id, out var list), $"Provider '{provider.Id}' has no models registered.");
            Assert.NotEmpty(list);
            var uniqueIds = list.Select(m => m.Id).Distinct(StringComparer.OrdinalIgnoreCase).Count();
            Assert.Equal(list.Count, uniqueIds);
        }

        var router = new RegistryLlmRouter(registry);
        var chatRoute = router.ResolveRoute("chat", includesPrivateMemory: true, allowCloudFallback: false);
        Assert.Equal("local_only", chatRoute.Model.PrivacyTier);

        var embRoute = router.ResolveRoute("embeddings", includesPrivateMemory: true, allowCloudFallback: false);
        Assert.Equal("bge-m3", embRoute.Model.Id);

        var sttRoute = router.ResolveRoute("stt", includesPrivateMemory: true, allowCloudFallback: false);
        Assert.Equal("sherpa_onnx", sttRoute.Provider.Id);
        Assert.Equal("whisper-large-v3", sttRoute.Model.Id);

        Assert.Equal("whisper-large-v3", new BrainOptions().SttModel);
        Assert.Equal("whisper-large-v3", new WakewordWorkerOptions(".", "python").SttModel);
        Assert.Contains(registry.Models, static m =>
            m.Provider == "sherpa_onnx" && m.Id == "qwen3-asr-0.6b" && m.Modality == "stt");
        Assert.Contains(registry.Models, static m =>
            m.Provider == "sherpa_onnx" && m.Id == "qwen3-asr-1.7b" && m.Modality == "stt");
        Assert.True(SttModelHelper.IsQwen3AsrModel("qwen3-asr-0.6b"));
        Assert.True(SttModelHelper.IsQwen3AsrModel("qwen:qwen3-asr-1.7b"));
        Assert.False(SttModelHelper.IsCloudSttModel("qwen3-asr-0.6b"));
        Assert.Contains(registry.Models, static m =>
            m.Provider == "sherpa_onnx" && m.Id == "parakeet-tdt-0.6b-v3" && m.Modality == "stt");
        Assert.Contains(registry.Models, static m =>
            m.Provider == "sherpa_onnx" && m.Id == "parakeet-tdt-0.6b-v2" && m.Modality == "stt");
        Assert.True(SttModelHelper.IsParakeetTdtModel("parakeet-tdt-0.6b-v3"));
        Assert.True(SttModelHelper.IsParakeetTdtModel("nvidia:parakeet-tdt-0.6b-v2"));
        Assert.False(SttModelHelper.IsCloudSttModel("parakeet-tdt-0.6b-v3"));
    }

    [Fact]
    public void PlatformEnvironment_DetectsCurrentHost_AndBuildsCrossPlatformEndpoints()
    {
        var env = PlatformEnvironmentInfo.Detect();
        Assert.NotEqual(AionaPlatformKind.Unknown, env.Platform);
        Assert.True(env.ProcessorCount >= 1);

        var endpoint = env.CreateWorkerEndpoint("wakeword");
        if (env.Platform == AionaPlatformKind.Windows)
        {
            Assert.StartsWith("pipe://", endpoint, StringComparison.Ordinal);
            Assert.Contains("python.exe", env.DefaultWorkerPythonRelativePath, StringComparison.Ordinal);
        }
        else
        {
            Assert.EndsWith("wakeword.sock", endpoint, StringComparison.Ordinal);
            Assert.Contains("python", env.DefaultWorkerPythonRelativePath, StringComparison.Ordinal);
        }
    }

    [Fact]
    public async Task SixTierMemory_SupportsHybridSearch_Contradictions_AndSpeakerIsolation()
    {
        var tmp = Path.Combine(Path.GetTempPath(), $"aiona_mem_{Guid.NewGuid():N}");
        Directory.CreateDirectory(tmp);
        try
        {
            var (_, ep, sem, proc, prosp) = CreateTempSqliteStores(tmp);
            var sensory = new InMemorySensoryBuffer(capacity: 4);
            for (var i = 0; i < 6; i++)
            {
                sensory.Push(new SensoryEvent("vad", "desk", "studio", "dirk", 0.9, $"hit-{i}", DateTimeOffset.UtcNow));
            }
            Assert.Equal(4, sensory.GetRecent(TimeSpan.FromMinutes(1)).Count);

            var working = new InMemoryWorkingMemoryStore();
            working.AppendTurn("s1", new WorkingTurn("user", "Dirk", "en", "Hello Aiona", DateTimeOffset.UtcNow));
            Assert.Equal("en", working.GetOrCreateSession("s1").LockedLanguage);

            var dirk = new SpeakerIdentity("dirk", "Dirk", 0.86, 0.14, SpeakerTrustLevel.Verified, DateTimeOffset.UtcNow);
            var guest = SpeakerIdentity.AnonymousGuest();

            await ep.SaveAsync(new EpisodicRecord(
                "ep_priv", "dirk", MemoryVisibility.Private, DateTimeOffset.UtcNow, "de", "studio",
                "Dirk prefers warm German Chatterbox voice settings", ["Chatterbox", "German"], 0.9, 0, null,
                [0.8f, 0.2f, 0.0f]));
            await ep.SaveAsync(new EpisodicRecord(
                "ep_house", null, MemoryVisibility.Household, DateTimeOffset.UtcNow, "de", "kitchen",
                "Kitchen timer usually set to ten minutes", ["timer"], 0.6, 0, null,
                [0.1f, 0.9f, 0.0f]));

            var guestHits = await ep.SearchAsync("Chatterbox", guest, limit: 5, queryEmbedding: [0.8f, 0.2f, 0.0f]);
            Assert.DoesNotContain(guestHits, r => r.EpisodeId == "ep_priv");

            var dirkHits = await ep.SearchAsync("Chatterbox", dirk, limit: 5, queryEmbedding: [0.8f, 0.2f, 0.0f]);
            Assert.Equal("ep_priv", dirkHits[0].EpisodeId);

            var t0 = DateTimeOffset.UtcNow.AddMinutes(-5);
            await sem.AssertFactAsync(new SemanticTriple("t1", "dirk", "default_model", "llama3.2", "dirk", MemoryVisibility.Private, 0.9, null, t0, null));
            await sem.AssertFactAsync(new SemanticTriple("t2", "dirk", "default_model", "gpt-oss:20b", "dirk", MemoryVisibility.Private, 0.95, null, DateTimeOffset.UtcNow, null));
            var facts = await sem.QueryFactsAsync("default_model", dirk);
            Assert.Single(facts);
            Assert.Equal("gpt-oss:20b", facts[0].ObjectValue);

            await proc.UpsertSkillAsync(new ProceduralSkill("sk1", "morning briefing", "dirk", MemoryVisibility.Private, "Read calendar and weather", ["weather", "calendar"], 3, DateTimeOffset.UtcNow));
            var skills = await proc.MatchSkillsAsync("Give me my morning briefing please", "dirk");
            Assert.Single(skills);

            await prosp.ScheduleAsync(new ProspectiveIntention("p1", "dirk", "studio", ProspectiveTriggerKind.SpeakerArrival, null, null, "Wakeword finished training", false, DateTimeOffset.UtcNow));
            var due = await prosp.GetDueAsync(DateTimeOffset.UtcNow, activeSpeakerId: "dirk", activeRoom: "studio");
            Assert.Single(due);
            await prosp.MarkCompletedAsync("p1");
            Assert.Empty(await prosp.GetDueAsync(DateTimeOffset.UtcNow, activeSpeakerId: "dirk", activeRoom: "studio"));
        }
        finally
        {
            Directory.Delete(tmp, recursive: true);
        }
    }

    [Fact]
    public async Task ToolPolicy_RestrictsGuests_AndIssuesTier2Challenge()
    {
        var tmp = Path.Combine(Path.GetTempPath(), $"aiona_tools_{Guid.NewGuid():N}");
        Directory.CreateDirectory(tmp);
        try
        {
            var (_, ep, _, _, prosp) = CreateTempSqliteStores(tmp);
            var evaluator = new SpeakerToolPolicyEvaluator();
            var registry = new AionaToolRegistry(evaluator);
            registry.Register(new SystemDiagnosticsTool());
            registry.Register(new ScheduleReminderTool(prosp));
            registry.Register(new ForgetRecentMemoriesTool(ep));

            var guest = SpeakerIdentity.AnonymousGuest();
            var dirk = new SpeakerIdentity("dirk", "Dirk", 0.88, 0.15, SpeakerTrustLevel.Verified, DateTimeOffset.UtcNow);

            var diag = await registry.ExecuteAsync("aiona.system.status", "{}", new ToolExecutionContext("t1", "s1", "desk", guest));
            Assert.True(diag.Succeeded);

            var guestRem = await registry.ExecuteAsync("aiona.memory.remind", """{"message":"Test"}""", new ToolExecutionContext("t2", "s1", "desk", guest));
            Assert.False(guestRem.Succeeded);

            var dirkForget = await registry.ExecuteAsync("aiona.memory.forget_recent", "{}", new ToolExecutionContext("t3", "s1", "desk", dirk));
            Assert.True(dirkForget.RequiresConfirmation);
            Assert.NotNull(dirkForget.ConfirmationChallenge);
            Assert.True(evaluator.VerifyConfirmation(dirkForget.ConfirmationChallenge!, dirkForget.ConfirmationChallenge!.Nonce, dirk, DateTimeOffset.UtcNow));

            var confirmed = await registry.ExecuteAsync("aiona.memory.forget_recent", "{}", new ToolExecutionContext("t4", "s1", "desk", dirk, dirkForget.ConfirmationChallenge!.Nonce));
            Assert.True(confirmed.Succeeded);
        }
        finally
        {
            Directory.Delete(tmp, recursive: true);
        }
    }

    [Fact]
    public async Task BrainEngine_HandlesWakewordStripping_InactivityTimeout_AndBargeIn()
    {
        var tmp = Path.Combine(Path.GetTempPath(), $"aiona_brain_{Guid.NewGuid():N}");
        Directory.CreateDirectory(tmp);
        try
        {
            var (_, ep, sem, proc, prosp) = CreateTempSqliteStores(tmp);
            var working = new InMemoryWorkingMemoryStore();
            var retriever = new HybridMemoryRetriever(ep, sem, proc, prosp);
            var consolidator = new SessionMemoryConsolidator(working, ep);
            var tools = new AionaToolRegistry(new SpeakerToolPolicyEvaluator());
            var registry = AiRegistryLoader.LoadFromFile(FindAiRegistryPath());
            var llm = new FakeStreamingLlm();

            await using var brain = new AionaBrainEngine(
                new BrainOptions(InactivityTimeoutSeconds: 60),
                llm,
                new RegistryLlmRouter(registry),
                new InMemorySensoryBuffer(),
                working,
                retriever,
                consolidator,
                tools,
                new InMemoryTtsWorker());

            Assert.Equal(BrainMode.Standby, brain.GetSnapshot().Mode);

            var wakeOnly = await brain.HandleWakewordAsync("aiona", "aiona", 0.91, trailingUtterance: "Hey Aiona!");
            Assert.Null(wakeOnly);
            Assert.Equal(BrainMode.ActiveListening, brain.GetSnapshot().Mode);
            Assert.Equal(0, llm.CallCount);

            var dirk = new SpeakerIdentity("dirk", "Dirk", 0.85, 0.1, SpeakerTrustLevel.Verified, DateTimeOffset.UtcNow);
            var resp = await brain.HandleWakewordAsync("aiona", "aiona", 0.95, trailingUtterance: "Hey Aiona, how is the weather tomorrow?", speaker: dirk);
            Assert.NotNull(resp);
            Assert.Equal("en", resp!.Language);
            Assert.Equal(1, llm.CallCount);
            Assert.DoesNotContain("Aiona", llm.LastUserMessage ?? string.Empty, StringComparison.OrdinalIgnoreCase);

            var timedOut = await brain.CheckInactivityTimeoutAsync(DateTimeOffset.UtcNow.AddSeconds(65));
            Assert.True(timedOut);
            Assert.Equal(BrainMode.Standby, brain.GetSnapshot().Mode);
            var archived = await ep.SearchAsync("weather", dirk, limit: 5);
            Assert.NotEmpty(archived);

            var (speakable, thinking) = OllamaChatClient.SplitThinking("<think>hidden reasoning</think>Hello **World**!", stripThinking: true);
            Assert.Equal("hidden reasoning", thinking);
            Assert.Equal("Hello World !", speakable);
        }
        finally
        {
            Directory.Delete(tmp, recursive: true);
        }
    }

    [Fact]
    public async Task SentenceChunker_SplitsStreamIncrementally()
    {
        static async IAsyncEnumerable<string> Tokens([EnumeratorCancellation] CancellationToken ct = default)
        {
            string[] pieces = ["Hello ", "Dirk. ", "How ", "are ", "you? ", "All good"];
            foreach (var p in pieces)
            {
                await Task.Yield();
                yield return p;
            }
        }

        var sentences = new List<string>();
        await foreach (var s in SentenceChunker.ChunkToSentencesAsync(Tokens()))
        {
            sentences.Add(s);
        }

        Assert.Equal(["Hello Dirk.", "How are you?", "All good"], sentences);
    }

    [Fact]
    public async Task InMemorySqliteDatabase_PersistsAcrossConnections()
    {
        using var db = new SqliteMemoryDatabase(":memory:");
        db.InitializeSchema();
        var ep = new SqliteEpisodicMemoryStore(db);
        var speaker = new SpeakerIdentity("dirk", "Dirk", 0.9, 0.2, SpeakerTrustLevel.Verified, DateTimeOffset.UtcNow);
        await ep.SaveAsync(new EpisodicRecord("ep_mem1", "dirk", MemoryVisibility.Private, DateTimeOffset.UtcNow, "de", "desk", "Test memory persistence", ["test"], 0.8, 0, null));
        var hits = await ep.SearchAsync("persistence", speaker);
        Assert.Single(hits);
    }
}
