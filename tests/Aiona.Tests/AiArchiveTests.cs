using System.Text.Json;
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

public sealed class AiArchiveTests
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
    public void AiArchiveOptions_DefaultsToActiveInDevelopmentOnly()
    {
        var defaults = new AiArchiveOptions();
        Assert.True(defaults.IsActive(isDevelopmentEnvironment: true));
        Assert.False(defaults.IsActive(isDevelopmentEnvironment: false));

        var forcedOn = new AiArchiveOptions(Enabled: true);
        Assert.True(forcedOn.IsActive(isDevelopmentEnvironment: false));

        var forcedOff = new AiArchiveOptions(Enabled: false);
        Assert.False(forcedOff.IsActive(isDevelopmentEnvironment: true));
    }

    [Fact]
    public void BrainOptions_DeserializesSnakeCaseAiArchiveConfig()
    {
        const string json = """
        {
          "ai_archive": {
            "enabled": true,
            "archive_dir": "custom/ai_archive",
            "capture_turns": true,
            "capture_tts": false,
            "include_system_prompt": false,
            "include_thinking": false,
            "max_retention_days": 14
          }
        }
        """;

        var parsed = JsonSerializer.Deserialize(json, AionaCoreJsonContext.Default.BrainOptions);
        Assert.NotNull(parsed);
        Assert.NotNull(parsed!.AiArchive);
        Assert.True(parsed.AiArchive!.Enabled);
        Assert.Equal("custom/ai_archive", parsed.AiArchive.ArchiveDirectory);
        Assert.True(parsed.AiArchive.CaptureTurns);
        Assert.False(parsed.AiArchive.CaptureTts);
        Assert.False(parsed.AiArchive.IncludeSystemPrompt);
        Assert.False(parsed.AiArchive.IncludeThinking);
        Assert.Equal(14, parsed.AiArchive.MaxRetentionDays);
    }

    [Fact]
    public async Task AiArchiveStore_ArchivesOnlyWhenActive_AndPersistsTurnAndTtsMetadata()
    {
        var tmp = Path.Combine(Path.GetTempPath(), $"aiona_ai_arch_{Guid.NewGuid():N}");
        Directory.CreateDirectory(tmp);
        try
        {
            var prodStore = new AiArchiveStore(
                new AiArchiveOptions(Enabled: null, ArchiveDirectory: "ai_archive"),
                tmp,
                environmentName: "Production",
                isDevelopment: false);
            Assert.False(prodStore.IsActive);

            var skipped = await prodStore.RecordTurnAsync(new AiArchiveRecord(
                EventId: string.Empty,
                Kind: "llm_turn",
                TurnId: "turn_skip",
                CapturedAtUtc: DateTimeOffset.UtcNow,
                Environment: "Production",
                Source: "text_prompt",
                UserInput: "Hello",
                AssistantOutput: "Hi"));
            Assert.Null(skipped);
            Assert.False(Directory.Exists(prodStore.ResolvedDirectory));

            var devStore = new AiArchiveStore(
                new AiArchiveOptions(
                    Enabled: null,
                    ArchiveDirectory: "ai_archive",
                    IncludeSystemPrompt: false,
                    IncludeThinking: false),
                tmp,
                environmentName: "Development",
                isDevelopment: true);
            Assert.True(devStore.IsActive);

            var recordedTurn = await devStore.RecordTurnAsync(new AiArchiveRecord(
                EventId: string.Empty,
                Kind: "llm_turn",
                TurnId: "turn_01",
                CapturedAtUtc: DateTimeOffset.UtcNow,
                Environment: "Development",
                Source: "voice_turn",
                ModelId: "qwen3:4b",
                UserInput: "Wie ist das Wetter?",
                SystemPrompt: "SECRET PROMPT",
                ThinkingOutput: "internal reasoning",
                AssistantOutput: "Sonnig."));
            Assert.NotNull(recordedTurn);
            Assert.Null(recordedTurn!.SystemPrompt);
            Assert.Null(recordedTurn.ThinkingOutput);

            var recordedTts = await devStore.RecordTtsAsync(new AiArchiveRecord(
                EventId: string.Empty,
                Kind: "tts",
                TurnId: "turn_01",
                CapturedAtUtc: DateTimeOffset.UtcNow,
                Environment: "Development",
                Source: "python_tts_worker",
                Language: "de",
                TtsVoice: "chatterbox-v3:de",
                TtsText: "Sonnig.",
                TtsDurationSeconds: 1.4,
                TtsCompleted: true,
                ElapsedMs: 1850));
            Assert.NotNull(recordedTts);

            var status = devStore.GetStatus();
            Assert.True(status.Active);
            Assert.Equal(2, status.EntryCount);
            Assert.True(status.TotalBytes > 0);

            var recent = devStore.ListRecent(10);
            Assert.Equal(2, recent.Count);
            Assert.Contains(recent, static r => r.Kind == "llm_turn" && r.TurnId == "turn_01");
            Assert.Contains(recent, static r => r.Kind == "tts" && r.TtsVoice == "chatterbox-v3:de");
        }
        finally
        {
            Directory.Delete(tmp, recursive: true);
        }
    }

    [Fact]
    public async Task BrainEngine_AndInMemoryTtsWorker_ArchiveTurnAndTtsMetadata_WhenActive()
    {
        var tmp = Path.Combine(Path.GetTempPath(), $"aiona_ai_e2e_{Guid.NewGuid():N}");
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

            var aiArchive = new AiArchiveStore(
                new AiArchiveOptions(Enabled: true, ArchiveDirectory: "ai_archive"),
                tmp,
                environmentName: "Development",
                isDevelopment: true);
            var tts = new InMemoryTtsWorker(aiArchive);

            await using var brain = new AionaBrainEngine(
                new BrainOptions(StartInStandby: false),
                llm,
                new RegistryLlmRouter(registry),
                new InMemorySensoryBuffer(),
                working,
                retriever,
                consolidator,
                tools,
                tts,
                aiArchive);

            var resp = await brain.SubmitTextPromptAsync("How is the weather?", SpeakerIdentity.AnonymousGuest(), "en");
            Assert.Equal("It will be sunny.", resp.ReplyText);

            var recent = aiArchive.ListRecent(10);
            Assert.Equal(2, recent.Count);

            var turnRecord = Assert.Single(recent, static r => r.Kind == "llm_turn");
            Assert.Equal(resp.TurnId, turnRecord.TurnId);
            Assert.Equal("How is the weather?", turnRecord.UserInput);
            Assert.Equal("It will be sunny.", turnRecord.AssistantOutput);
            Assert.NotNull(turnRecord.SystemPrompt);
            Assert.NotEmpty(turnRecord.HistoryMessages!);

            var ttsRecord = Assert.Single(recent, static r => r.Kind == "tts");
            Assert.Equal(resp.TurnId, ttsRecord.TurnId);
            Assert.Equal("It will be sunny.", ttsRecord.TtsText);
            Assert.True(ttsRecord.TtsCompleted);
        }
        finally
        {
            Directory.Delete(tmp, recursive: true);
        }
    }
}
