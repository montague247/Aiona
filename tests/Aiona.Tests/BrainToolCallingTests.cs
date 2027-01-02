using System.Net;
using System.Text;
using System.Text.Json;
using Aiona.Brain.Orchestration;
using Aiona.Core.Config;
using Aiona.Core.Domain;
using Aiona.Core.Json;
using Aiona.Host;
using Aiona.Llm.Abstractions;
using Aiona.Llm.Clients;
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

public sealed class BrainToolCallingTests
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
    public async Task OllamaChatClient_SerializesTools_ParsesNativeThinkingAndToolCalls_AndRoundTripsToolResult()
    {
        var capturedBodies = new List<string>();
        var callIndex = 0;
        var handler = new FakeHttpMessageHandler((_, bodyBytes) =>
        {
            capturedBodies.Add(Encoding.UTF8.GetString(bodyBytes));

            callIndex++;
            if (callIndex == 1)
            {
                const string ndjson =
                    """{"model":"gpt-oss:20b","message":{"role":"assistant","content":"","thinking":"Need speaker list."},"done":false}""" + "\n" +
                    """{"model":"gpt-oss:20b","message":{"role":"assistant","content":"","tool_calls":[{"id":"call_01","function":{"index":0,"name":"aiona.speaker.list","arguments":{"language":"de"}}}]},"done":true}""" + "\n";
                return new HttpResponseMessage(HttpStatusCode.OK)
                {
                    Content = new StringContent(ndjson, Encoding.UTF8, "application/x-ndjson"),
                };
            }

            const string finalNdjson =
                """{"model":"gpt-oss:20b","message":{"role":"assistant","content":"Dirk ist registriert."},"done":true}""" + "\n";
            return new HttpResponseMessage(HttpStatusCode.OK)
            {
                Content = new StringContent(finalNdjson, Encoding.UTF8, "application/x-ndjson"),
            };
        });

        using var http = new HttpClient(handler);
        var client = new OllamaChatClient(http, "http://127.0.0.1:11434");

        var tools = new[]
        {
            new LlmToolDefinition(
                Name: "aiona.speaker.list",
                Description: "List registered speakers.",
                ParametersSchemaJson: """{"type":"object","properties":{"language":{"type":"string"}}}"""),
        };

        var round1Req = new LlmCompletionRequest(
            ModelId: "gpt-oss:20b",
            SystemPrompt: "You are Aiona.",
            Messages: [new ChatMessageDto("user", "Wer ist registriert?")],
            Tools: tools);
        var round1Resp = await client.CompleteAsync(round1Req);

        Assert.Equal("Need speaker list.", round1Resp.ThinkingText);
        var toolCall = Assert.Single(round1Resp.ToolCalls);
        Assert.Equal("call_01", toolCall.CallId);
        Assert.Equal("aiona.speaker.list", toolCall.ToolName);
        Assert.Contains("\"language\":\"de\"", toolCall.ArgumentsJson, StringComparison.Ordinal);

        using var reqDoc = JsonDocument.Parse(capturedBodies[0]);
        Assert.True(reqDoc.RootElement.TryGetProperty("tools", out var toolsEl));
        Assert.Equal("aiona.speaker.list", toolsEl[0].GetProperty("function").GetProperty("name").GetString());

        var round2Req = new LlmCompletionRequest(
            ModelId: "gpt-oss:20b",
            SystemPrompt: "You are Aiona.",
            Messages:
            [
                new ChatMessageDto("user", "Wer ist registriert?"),
                new ChatMessageDto("assistant", string.Empty, ToolCalls: round1Resp.ToolCalls),
                new ChatMessageDto("tool", """{"count":1,"speakers":[{"name":"Dirk"}]}""", ToolCallId: toolCall.CallId, ToolName: toolCall.ToolName),
            ],
            Tools: tools);
        var round2Resp = await client.CompleteAsync(round2Req);

        Assert.Equal("Dirk ist registriert.", round2Resp.SpeakableText);
        using var req2Doc = JsonDocument.Parse(capturedBodies[1]);
        var messages2 = req2Doc.RootElement.GetProperty("messages");
        Assert.Equal("tool", messages2[3].GetProperty("role").GetString());
        Assert.Equal("aiona.speaker.list", messages2[3].GetProperty("tool_name").GetString());
    }

    [Fact]
    public async Task BrainVoiceTranscriptHandler_DrivesMultiTurnSpeakerRegistrationAndListing_ViaAiToolCalls()
    {
        var tmp = Path.Combine(Path.GetTempPath(), $"aiona_brain_tools_{Guid.NewGuid():N}");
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

            var llm = new ScriptedToolCallingLlm();
            // Turn 1 (DE register without name): Round 1 emits tool_call -> Round 2 speaks question
            llm.Enqueue(_ => new LlmCompletionResponse(
                "gpt-oss:20b",
                "",
                "",
                "User wants to register without giving a name.",
                [new ChatToolCall("c1", "aiona.speaker.register", """{"language":"de"}""")],
                12));
            llm.Enqueue(req =>
            {
                var toolMsg = req.Messages[^1];
                Assert.Equal("tool", toolMsg.Role);
                Assert.Contains("awaiting_name", toolMsg.Content, StringComparison.Ordinal);
                return new LlmCompletionResponse("gpt-oss:20b", "Wie heißt du?", "Wie heißt du?", "", [], 8);
            });

            // Turn 2 (DE follow-up name "Lukas"): Round 1 emits tool_call -> Round 2 confirms
            llm.Enqueue(req =>
            {
                Assert.Contains(req.Messages, m => m.Role == "assistant" && m.Content.Contains("Wie heißt du?", StringComparison.Ordinal));
                return new LlmCompletionResponse(
                    "gpt-oss:20b",
                    "",
                    "",
                    "",
                    [new ChatToolCall("c2", "aiona.speaker.register", """{"name":"Lukas","language":"de"}""")],
                    11);
            });
            llm.Enqueue(req =>
            {
                var toolMsg = req.Messages[^1];
                Assert.Contains("Lukas", toolMsg.Content, StringComparison.Ordinal);
                return new LlmCompletionResponse("gpt-oss:20b", "Danke Lukas, bitte lies die Sätze vor.", "Danke Lukas, bitte lies die Sätze vor.", "", [], 9);
            });

            // Turn 3 (EN listing via underscored alias `aiona_speaker_list`): Round 1 emits tool_call -> Round 2 speaks list
            llm.Enqueue(_ => new LlmCompletionResponse(
                "gpt-oss:20b",
                "",
                "",
                "",
                [new ChatToolCall("c3", "aiona_speaker_list", """{"language":"en"}""")],
                10));
            llm.Enqueue(req =>
            {
                var toolMsg = req.Messages[^1];
                Assert.Contains("spk_dirk_01", toolMsg.Content, StringComparison.Ordinal);
                return new LlmCompletionResponse("gpt-oss:20b", "Registered speaker is Dirk.", "Registered speaker is Dirk.", "", [], 7);
            });

            var reg = AiRegistryLoader.LoadFromFile(FindAiRegistryPath());
            var aiArchive = new AiArchiveStore(
                new AiArchiveOptions(Enabled: true, ArchiveDirectory: "ai_archive"),
                tmp,
                environmentName: "Development",
                isDevelopment: true);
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
                tts,
                aiArchive);

            var handler = new BrainVoiceTranscriptHandler(brain);
            var now = DateTimeOffset.UtcNow;

            await brain.HandleWakewordAsync("aiona", "aiona", 0.96);
            var t1 = await handler.HandleTranscriptAsync(new SttTranscriptEvent("Bitte neue Stimme registrieren", "de", 1200, 35, "local", "office", now));
            var t2 = await handler.HandleTranscriptAsync(new SttTranscriptEvent("Mein Name ist Lukas", "de", 900, 25, "local", "office", now.AddSeconds(2)));
            var t3 = await handler.HandleTranscriptAsync(new SttTranscriptEvent("Who is registered?", "en", 1000, 25, "local", "office", now.AddSeconds(4)));

            Assert.NotNull(t1);
            Assert.Contains("aiona.speaker.register", t1!.ToolCallsExecuted);
            Assert.Equal("Wie heißt du?", t1.ReplyText);

            Assert.NotNull(t2);
            Assert.Contains("aiona.speaker.register", t2!.ToolCallsExecuted);
            Assert.Contains("Lukas", t2.ReplyText, StringComparison.Ordinal);

            Assert.NotNull(t3);
            Assert.Contains("aiona.speaker.list", t3!.ToolCallsExecuted);
            Assert.Contains("Dirk", t3.ReplyText, StringComparison.Ordinal);

            // Every turn provided tool schemas to the LLM
            Assert.All(llm.RecordedRequests, r => Assert.NotEmpty(r.Tools!));

            // Archive persisted tool calls & native thinking
            var archivedTurns = aiArchive.ListRecent(10).Where(static r => r.Kind == "llm_turn").ToList();
            Assert.Equal(3, archivedTurns.Count);
            Assert.Contains(archivedTurns, static a => a.ThinkingOutput == "User wants to register without giving a name.");
            Assert.Contains(archivedTurns, static a => a.ExecutedTools is { Count: 1 } && a.ExecutedTools[0] == "aiona.speaker.list");
        }
        finally
        {
            Directory.Delete(tmp, recursive: true);
        }
    }
}
