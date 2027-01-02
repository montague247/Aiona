using System.Net;
using System.Text;
using Aiona.Brain.Orchestration;
using Aiona.Core.Config;
using Aiona.Core.Domain;
using Aiona.Core.Json;
using Aiona.Llm.Clients;
using Aiona.Llm.Routing;
using Aiona.Memory.Services;
using Aiona.Memory.Sqlite;
using Aiona.Memory.Stores;
using Aiona.Tools.Builtins;
using Aiona.Tools.Policy;
using Aiona.Tools.Registry;

namespace Aiona.Tests;

public sealed class OllamaModelSelectionTests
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
    public async Task OllamaChatClient_ListsInstalledModelsFromTags_AndHandlesErrors()
    {
        var handler = new FakeHttpMessageHandler((req, _) =>
        {
            if (req.RequestUri?.AbsolutePath == "/api/tags")
            {
                return FakeHttpMessageHandler.JsonResponse(
                    """{"models":[{"name":"bge-m3:latest"},{"name":"qwen3:8b"},{"name":"llama3.2:3b"}]}""");
            }

            return FakeHttpMessageHandler.JsonResponse("{}", HttpStatusCode.NotFound);
        });

        using var http = new HttpClient(handler);
        var client = new OllamaChatClient(http, "http://127.0.0.1:11434");
        var models = await client.ListAvailableModelsAsync();

        Assert.Equal(["bge-m3:latest", "qwen3:8b", "llama3.2:3b"], models);
        Assert.True(await client.IsReachableAsync());

        var failHandler = new FakeHttpMessageHandler((_, _) =>
            new HttpResponseMessage(HttpStatusCode.ServiceUnavailable));
        using var failHttp = new HttpClient(failHandler);
        var failClient = new OllamaChatClient(failHttp, "http://127.0.0.1:11434");
        Assert.Empty(await failClient.ListAvailableModelsAsync());
    }

    [Fact]
    public async Task BrainEngine_SelectsAvailableOllamaChatModel_IncludesContext_AndSpeaksViaTts()
    {
        var capturedBodies = new List<string>();
        var handler = new FakeHttpMessageHandler((req, _) =>
        {
            if (req.RequestUri?.AbsolutePath == "/api/tags")
            {
                return FakeHttpMessageHandler.JsonResponse(
                    """{"models":[{"name":"bge-m3:latest"},{"name":"qwen3:8b"}]}""");
            }

            if (req.RequestUri?.AbsolutePath == "/api/chat")
            {
                capturedBodies.Add(Encoding.UTF8.GetString(req.Content!.ReadAsByteArrayAsync().GetAwaiter().GetResult()));
                const string ndjson =
                    "{\"message\":{\"role\":\"assistant\",\"content\":\"Hallo Dirk! \"},\"done\":false}\n" +
                    "{\"message\":{\"role\":\"assistant\",\"content\":\"Es geht mir gut.\"},\"done\":true}\n";
                return new HttpResponseMessage(HttpStatusCode.OK)
                {
                    Content = new StringContent(ndjson, Encoding.UTF8, "application/x-ndjson"),
                };
            }

            return FakeHttpMessageHandler.JsonResponse("{}", HttpStatusCode.NotFound);
        });

        using var http = new HttpClient(handler);
        var ollama = new OllamaChatClient(http, "http://127.0.0.1:11434");

        var tmp = Path.Combine(Path.GetTempPath(), $"aiona_ollama_ctx_{Guid.NewGuid():N}");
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
            var working = new InMemoryWorkingMemoryStore();
            var retriever = new HybridMemoryRetriever(ep, sem, proc, prosp);
            var consolidator = new SessionMemoryConsolidator(working, ep);
            var tools = new AionaToolRegistry(new SpeakerToolPolicyEvaluator());
            tools.Register(new ListSpeakersTool(new RegisterSpeakerToolOptions(ProfilesPath: profilesPath)));

            var tts = new RecordingTtsWorker();
            var reg = AiRegistryLoader.LoadFromFile(FindAiRegistryPath());
            await using var brain = new AionaBrainEngine(
                new BrainOptions(PrimaryOllamaModel: "gpt-oss:20b", TtsVoice: "chatterbox-v3:de"),
                ollama,
                new RegistryLlmRouter(reg),
                new InMemorySensoryBuffer(),
                working,
                retriever,
                consolidator,
                tools,
                tts);

            var dirk = new SpeakerIdentity("spk_dirk_01", "Dirk", 0.92, 0.2, SpeakerTrustLevel.Verified, DateTimeOffset.UtcNow);
            await brain.HandleWakewordAsync("aiona", "aiona", 0.95, speaker: dirk);
            var turn = await brain.SubmitVoiceTranscriptAsync("Hallo Aiona, wie geht es dir?", "de", dirk, "local", "office");

            Assert.NotNull(turn);
            Assert.Equal("qwen3:8b", turn!.ModelId);
            Assert.Equal("qwen3:8b", brain.GetSnapshot().ActiveOllamaModel);
            Assert.Equal("Hallo Dirk! Es geht mir gut.", turn.ReplyText);

            Assert.Single(capturedBodies);
            var reqText = capturedBodies[0];
            using var reqDoc = System.Text.Json.JsonDocument.Parse(reqText);
            Assert.Equal("qwen3:8b", reqDoc.RootElement.GetProperty("model").GetString());
            var sysContent = reqDoc.RootElement.GetProperty("messages")[0].GetProperty("content").GetString() ?? string.Empty;
            Assert.Contains("Your name is Aiona", sysContent, StringComparison.Ordinal);
            Assert.Contains("Registered speakers: Dirk", sysContent, StringComparison.Ordinal);
            Assert.Contains("Local date & time:", sysContent, StringComparison.Ordinal);
            Assert.Contains("Active speaker: Dirk", sysContent, StringComparison.Ordinal);
            Assert.Contains("Host environment:", sysContent, StringComparison.Ordinal);

            Assert.Equal(2, tts.SpokenRequests.Count);
            Assert.Equal("Hallo Dirk!", tts.SpokenRequests[0].Text);
            Assert.Equal("Es geht mir gut.", tts.SpokenRequests[1].Text);
            Assert.All(tts.SpokenRequests, r => Assert.Equal("de", r.Language));
        }
        finally
        {
            Directory.Delete(tmp, recursive: true);
        }
    }
}
