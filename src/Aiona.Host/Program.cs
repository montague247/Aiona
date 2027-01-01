using System.Text.Json;
using System.Text.Json.Serialization;
using Aiona.Brain.Abstractions;
using Aiona.Brain.Orchestration;
using Aiona.Core.Config;
using Aiona.Core.Domain;
using Aiona.Core.Json;
using Aiona.Core.Logging;
using Aiona.Core.Platform;
using Aiona.Llm.Abstractions;
using Aiona.Llm.Clients;
using Aiona.Llm.Routing;
using Aiona.Memory.Abstractions;
using Aiona.Memory.Services;
using Aiona.Memory.Sqlite;
using Aiona.Memory.Stores;
using Aiona.Tools.Abstractions;
using Aiona.Tools.Builtins;
using Aiona.Tools.Policy;
using Aiona.Tools.Registry;
using Aiona.Workers.Contracts;
using Aiona.Workers.Runtime;
using Charon.Hosting;
using Serilog;

namespace Aiona.Host;

public sealed record ModeRequest([property: JsonPropertyName("mode")] string Mode);
public sealed record ChatRequest([property: JsonPropertyName("text")] string Text, [property: JsonPropertyName("language")] string? Language = null);
public sealed record MemoryRecallHttpRequest([property: JsonPropertyName("query")] string Query);
public sealed record HostHealthDto(string Status, string Platform, string Architecture, bool IsRaspberryPi, int ToolsCount, int WorkersCount);

[JsonSourceGenerationOptions(
    PropertyNameCaseInsensitive = true,
    UseStringEnumConverter = true,
    DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull)]
[JsonSerializable(typeof(ModeRequest))]
[JsonSerializable(typeof(ChatRequest))]
[JsonSerializable(typeof(MemoryRecallHttpRequest))]
[JsonSerializable(typeof(HostHealthDto))]
[JsonSerializable(typeof(BrainStateSnapshot))]
[JsonSerializable(typeof(TurnResponse))]
[JsonSerializable(typeof(AiRegistryDocument))]
[JsonSerializable(typeof(MemoryRecallResult))]
[JsonSerializable(typeof(IReadOnlyList<ToolDescriptor>))]
[JsonSerializable(typeof(IReadOnlyList<WorkerHealthStatus>))]
internal sealed partial class AionaHostJsonContext : JsonSerializerContext;

internal sealed class BrainServiceOptions(string configPath) : IServiceOptions
{
    public string ConfigPath => configPath;
}

internal sealed class BrainInactivityMonitorWorker : WorkerBase
{
    private readonly IAionaBrain _brain;

    public BrainInactivityMonitorWorker(IHostApplicationLifetime lifetime, IAionaBrain brain)
        : base(lifetime)
    {
        _brain = brain;
    }

    protected override async Task OnExecute(CancellationToken cancellationToken)
    {
        await _brain.CheckInactivityTimeoutAsync(DateTimeOffset.UtcNow, cancellationToken);
    }
}

public static class Program
{
    public static async Task Main(string[] args)
    {
        AionaLogging.ConfigureGlobalLogger();
        try
        {
            var registryPath = ResolveExistingPath("config/ai_registry.json");
            var brainCfgPath = File.Exists("config/aiona.brain.json") ? "config/aiona.brain.json" : "config/ui.json";
            var options = AiRegistryLoader.LoadBrainOptionsOrDefault(brainCfgPath);
            var registry = registryPath is not null
                ? AiRegistryLoader.LoadFromFile(registryPath)
                : new AiRegistryDocument("1.0.0", "empty", "", [], [], [], []);

            var builder = WebApplication.CreateSlimBuilder(args);
            builder.Logging.ClearProviders();
            builder.Logging.AddSerilog(Log.Logger, dispose: false);
            builder.Services.ConfigureHttpJsonOptions(o =>
                o.SerializerOptions.TypeInfoResolverChain.Insert(0, AionaHostJsonContext.Default));

            builder.Services.AddSingleton(options);
            builder.Services.AddSingleton(registry);
            builder.Services.AddSingleton<IServiceOptions>(new BrainServiceOptions(Path.GetFullPath(brainCfgPath)));

            var db = new SqliteMemoryDatabase(options.SqliteMemoryPath);
            db.InitializeSchema();
            builder.Services.AddSingleton(db);
            builder.Services.AddSingleton<ISensoryBuffer>(new InMemorySensoryBuffer());
            builder.Services.AddSingleton<IWorkingMemoryStore>(new InMemoryWorkingMemoryStore());
            builder.Services.AddSingleton<IEpisodicMemoryStore, SqliteEpisodicMemoryStore>();
            builder.Services.AddSingleton<ISemanticMemoryStore, SqliteSemanticMemoryStore>();
            builder.Services.AddSingleton<IProceduralMemoryStore, SqliteProceduralMemoryStore>();
            builder.Services.AddSingleton<IProspectiveMemoryStore, SqliteProspectiveMemoryStore>();
            builder.Services.AddSingleton<IMemoryRetriever, HybridMemoryRetriever>();
            builder.Services.AddSingleton<IMemoryConsolidator, SessionMemoryConsolidator>();

            builder.Services.AddSingleton(new HttpClient { Timeout = TimeSpan.FromSeconds(120) });
            builder.Services.AddSingleton<IAionaChatClient>(sp =>
                new OllamaChatClient(sp.GetRequiredService<HttpClient>(), options.OllamaBaseUrl));
            builder.Services.AddSingleton<ILlmRouter, RegistryLlmRouter>();

            builder.Services.AddSingleton<IToolPolicyEvaluator, SpeakerToolPolicyEvaluator>();
            builder.Services.AddSingleton<IToolRegistry>(sp =>
            {
                var reg = new AionaToolRegistry(sp.GetRequiredService<IToolPolicyEvaluator>());
                reg.Register(new SystemDiagnosticsTool());
                reg.Register(new ForgetRecentMemoriesTool(sp.GetRequiredService<IEpisodicMemoryStore>()));
                reg.Register(new ScheduleReminderTool(sp.GetRequiredService<IProspectiveMemoryStore>()));
                return reg;
            });

            builder.Services.AddSingleton<IWorkerSupervisor>(_ => new CrossPlatformWorkerSupervisor());
            builder.Services.AddSingleton<ITtsWorker, InMemoryTtsWorker>();
            builder.Services.AddSingleton<IAionaBrain, AionaBrainEngine>();

            builder.Services.AddHostedService<WorkerSupervisorHostedService>();
            builder.Services.AddHostedService<BrainInactivityMonitorWorker>();

            var app = builder.Build();

            app.MapGet("/healthz", (IToolRegistry tools, IWorkerSupervisor workers) =>
            {
                var p = PlatformEnvironmentInfo.Detect();
                return Results.Ok(new HostHealthDto(
                    "ok",
                    p.Platform.ToString(),
                    p.Architecture.ToString(),
                    p.IsRaspberryPi,
                    tools.ListAll().Count,
                    workers.GetStatuses().Count));
            });

            app.MapGet("/api/state", (IAionaBrain brain) => Results.Ok(brain.GetSnapshot()));
            app.MapPost("/api/mode", async (ModeRequest req, IAionaBrain brain, CancellationToken ct) =>
            {
                var mode = Enum.TryParse<BrainMode>(req.Mode, ignoreCase: true, out var m)
                    ? m
                    : BrainMode.Standby;
                return Results.Ok(await brain.SetModeAsync(mode, "http api", ct));
            });
            app.MapPost("/api/chat", async (ChatRequest req, IAionaBrain brain, CancellationToken ct) =>
                Results.Ok(await brain.SubmitTextPromptAsync(req.Text, languageHint: req.Language, cancellationToken: ct)));
            app.MapPost("/api/barge-in", async (IAionaBrain brain, CancellationToken ct) =>
            {
                await brain.TriggerBargeInAsync(ct);
                return Results.Ok(brain.GetSnapshot());
            });
            app.MapGet("/api/tools", (IToolRegistry tools) => Results.Ok(tools.ListAll()));
            app.MapGet("/api/workers", (IWorkerSupervisor workers) => Results.Ok(workers.GetStatuses()));
            app.MapGet("/api/registry", (AiRegistryDocument reg) => Results.Ok(reg));
            app.MapPost("/api/memory/recall", async (MemoryRecallHttpRequest req, IMemoryRetriever retriever, CancellationToken ct) =>
            {
                var res = await retriever.RecallAsync(new MemoryRecallQuery(req.Query, SpeakerIdentity.AnonymousGuest(), "de"), ct);
                return Results.Ok(res);
            });
            app.MapGet("/api/events", async (HttpContext ctx, IAionaBrain brain, CancellationToken ct) =>
            {
                ctx.Response.Headers.ContentType = "text/event-stream; charset=utf-8";
                ctx.Response.Headers.CacheControl = "no-store";
                var initial = JsonSerializer.Serialize(brain.GetSnapshot(), AionaHostJsonContext.Default.BrainStateSnapshot);
                await ctx.Response.WriteAsync($"data: {initial}\n\n", ct);
                await ctx.Response.Body.FlushAsync(ct);

                await foreach (var snap in brain.StateStream.ReadAllAsync(ct))
                {
                    var line = JsonSerializer.Serialize(snap, AionaHostJsonContext.Default.BrainStateSnapshot);
                    await ctx.Response.WriteAsync($"data: {line}\n\n", ct);
                    await ctx.Response.Body.FlushAsync(ct);
                }
            });

            Log.Information("Aiona.Host (.NET 10 NativeAOT) starting on {Platform}", PlatformEnvironmentInfo.Detect().Platform);
            await app.RunAsync();
        }
        finally
        {
            await Log.CloseAndFlushAsync();
        }
    }

    private static string? ResolveExistingPath(string relPath)
    {
        var candidates = new[]
        {
            Path.GetFullPath(relPath),
            Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, relPath))
        };
        return candidates.FirstOrDefault(File.Exists);
    }
}
