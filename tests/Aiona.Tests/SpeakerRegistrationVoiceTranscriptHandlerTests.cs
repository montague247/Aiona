using Aiona.Brain.Orchestration;
using Aiona.Core.Config;
using Aiona.Core.Domain;
using Aiona.Core.Json;
using Aiona.Host;
using Aiona.Llm.Routing;
using Aiona.Memory.Services;
using Aiona.Memory.Sqlite;
using Aiona.Memory.Stores;
using Aiona.Tools.Builtins;
using Aiona.Tools.Policy;
using Aiona.Tools.Registry;
using Aiona.Workers.Contracts;
using Aiona.Workers.Runtime;

namespace Aiona.Tests;

public sealed class SpeakerRegistrationVoiceTranscriptHandlerTests
{
    private static string FindAiRegistryPath()
    {
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        for (var i = 0; i < 8 && dir is not null; i++)
        {
            var candidate = Path.Combine(dir.FullName, "config", "ai_registry.json");
            if (File.Exists(candidate))
            {
                return candidate;
            }

            dir = dir.Parent;
        }

        throw new FileNotFoundException("Could not locate config/ai_registry.json from test output directory.");
    }

    [Fact]
    public async Task Handler_DrivesEnglishAndGermanRegistrationAndListing()
    {
        var tmp = Path.Combine(Path.GetTempPath(), $"aiona_voice_handler_{Guid.NewGuid():N}");
        Directory.CreateDirectory(tmp);
        try
        {
            var profilesPath = Path.Combine(tmp, "profiles.json");
            await File.WriteAllTextAsync(profilesPath, """
            {
              "version": 1,
              "speakers": {
                "Dirk": { "speaker_id": "spk_dirk_01", "language": "de", "samples": [{}] }
              }
            }
            """);

            using var db = new SqliteMemoryDatabase(Path.Combine(tmp, "mem.db"));
            db.InitializeSchema();
            var ep = new SqliteEpisodicMemoryStore(db);
            var sem = new SqliteSemanticMemoryStore(db);
            var proc = new SqliteProceduralMemoryStore(db);
            var prosp = new SqliteProspectiveMemoryStore(db);
            var sensory = new InMemorySensoryBuffer();
            var working = new InMemoryWorkingMemoryStore();
            var retriever = new HybridMemoryRetriever(ep, sem, proc, prosp);
            var consolidator = new SessionMemoryConsolidator(working, ep);

            var innerTools = new AionaToolRegistry(new SpeakerToolPolicyEvaluator());
            var spkOpts = new RegisterSpeakerToolOptions(
                ProfilesPath: profilesPath,
                RecordingsDirectory: Path.Combine(tmp, "recordings"),
                DefaultLanguage: "en");
            innerTools.Register(new RegisterSpeakerTool(spkOpts));
            innerTools.Register(new ListSpeakersTool(spkOpts));
            var tools = new RecordingToolRegistry(innerTools);

            var reg = AiRegistryLoader.LoadFromFile(FindAiRegistryPath());
            var llm = new FakeStreamingLlm();
            var tts = new RecordingTtsWorker();
            await using var brain = new AionaBrainEngine(
                new BrainOptions(WakewordEnabled: false),
                llm,
                new RegistryLlmRouter(reg),
                sensory,
                working,
                retriever,
                consolidator,
                tools,
                tts);

            var handler = new SpeakerRegistrationVoiceTranscriptHandler(brain, tools, tts);
            var now = DateTimeOffset.UtcNow;

            // Multi-turn German registration (step 1 asks for name, step 2 supplies name)
            await handler.HandleTranscriptAsync(new SttTranscriptEvent(
                "Bitte neue Stimme registrieren",
                "de",
                1200,
                40,
                "local",
                "office",
                now));

            // Listing while pending should execute aiona.speaker.list instead of treating query as a name
            await handler.HandleTranscriptAsync(new SttTranscriptEvent(
                "Wer ist registriert?",
                "de",
                1000,
                30,
                "local",
                "office",
                now.AddSeconds(2)));

            // Follow-up German name completes awaiting_name -> awaiting_samples
            await handler.HandleTranscriptAsync(new SttTranscriptEvent(
                "Mein Name ist Lukas",
                "de",
                900,
                25,
                "local",
                "office",
                now.AddSeconds(4)));

            // English listing and inline registration
            await handler.HandleTranscriptAsync(new SttTranscriptEvent(
                "List registered users",
                "en",
                1000,
                25,
                "local",
                "office",
                now.AddSeconds(6)));

            await handler.HandleTranscriptAsync(new SttTranscriptEvent(
                "Register my voice as Anna",
                "en",
                1100,
                30,
                "local",
                "office",
                now.AddSeconds(8)));

            // Normal STT utterance after wakeword routes to AionaBrainEngine -> LLM -> TTS
            var dirk = new SpeakerIdentity("spk_dirk_01", "Dirk", 0.91, 0.25, SpeakerTrustLevel.Verified, now.AddSeconds(9));
            await brain.HandleWakewordAsync("aiona", "aiona", 0.96, speaker: dirk);
            var turn = await handler.HandleTranscriptAsync(new SttTranscriptEvent(
                "How is the weather today?",
                "en",
                1400,
                35,
                "local",
                "office",
                now.AddSeconds(10),
                Speaker: dirk));

            Assert.Equal(6, tools.Invocations.Count);
            Assert.Equal("aiona.speaker.register", tools.Invocations[0].ToolName);
            Assert.Contains("Wie heißt du?", tools.Invocations[0].Result.SpokenHint, StringComparison.Ordinal);

            Assert.Equal("aiona.speaker.list", tools.Invocations[1].ToolName);
            Assert.Contains("Dirk (spk_dirk_01, 1 Sprachprobe)", tools.Invocations[1].Result.SpokenHint, StringComparison.Ordinal);

            Assert.Equal("aiona.speaker.register", tools.Invocations[2].ToolName);
            Assert.Contains("Lukas", tools.Invocations[2].Result.SpokenHint, StringComparison.Ordinal);

            Assert.Equal("aiona.speaker.list", tools.Invocations[3].ToolName);
            Assert.Contains("Dirk (spk_dirk_01, 1 sample)", tools.Invocations[3].Result.SpokenHint, StringComparison.Ordinal);

            Assert.Equal("aiona.speaker.register", tools.Invocations[4].ToolName);
            Assert.Contains("Anna", tools.Invocations[4].Result.SpokenHint, StringComparison.Ordinal);

            Assert.Equal("aiona.speaker.list", tools.Invocations[5].ToolName);

            Assert.NotNull(turn);
            Assert.Equal("It will be sunny.", turn!.ReplyText);
            Assert.Equal(1, llm.CallCount);
            Assert.True(tts.SpokenRequests.Count >= 6);
            Assert.Contains("It will be sunny.", tts.SpokenRequests[^1].Text, StringComparison.Ordinal);
        }
        finally
        {
            Directory.Delete(tmp, recursive: true);
        }
    }
}
