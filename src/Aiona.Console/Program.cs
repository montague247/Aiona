using Aiona.Brain.Orchestration;
using Aiona.Core.Config;
using Aiona.Core.Domain;
using Aiona.Core.Json;
using Aiona.Core.Logging;
using Aiona.Core.Platform;
using Aiona.Llm.Routing;
using Aiona.Memory.Services;
using Aiona.Memory.Sqlite;
using Aiona.Memory.Stores;
using Aiona.Tools.Builtins;
using Aiona.Tools.Policy;
using Aiona.Tools.Registry;
using Aiona.Workers.Runtime;
using Serilog;

namespace Aiona.Console;

public static class Program
{
    public static async Task<int> Main(string[] args)
    {
        AionaBanner.Print();
        AionaLogging.ConfigureGlobalLogger();
        try
        {
            var command = args.Length > 0 ? args[0].Trim().ToLowerInvariant() : "doctor";
            return command switch
            {
                "doctor" => RunDoctor(),
                "registry" => RunRegistry(),
                "demo" => await RunDemoAsync(),
                _ => PrintUsage()
            };
        }
        finally
        {
            await Log.CloseAndFlushAsync();
        }
    }

    private static int RunDoctor()
    {
        var env = PlatformEnvironmentInfo.Detect();
        Log.Information("Platform={Platform}, Arch={Arch}, OS={OS}, CPUs={Cpus}, IsRaspberryPi={Rpi}, ArmConstrained={ArmLow}",
            env.Platform, env.Architecture, env.OsDescription, env.ProcessorCount, env.IsRaspberryPi, env.IsArmConstrained);
        Log.Information("Worker Python Path={Python}, IPC Dir={IpcDir}", env.DefaultWorkerPythonRelativePath, env.DefaultIpcDirectory);

        var regPath = FindRepoFile("config/ai_registry.json");
        if (regPath is not null)
        {
            var reg = AiRegistryLoader.LoadFromFile(regPath);
            Log.Information("Loaded AI registry '{Name}' v{Version}: {Providers} providers, {Models} models, {Roles} roles",
                reg.RegistryName, reg.SchemaVersion, reg.Providers.Count, reg.Models.Count, reg.RoutingProfiles.Count);
        }
        else
        {
            Log.Warning("config/ai_registry.json not found relative to working directory or binary path.");
        }

        var workers = new CrossPlatformWorkerSupervisor(env).DiscoverDefaultWorkers(Environment.CurrentDirectory);
        foreach (var w in workers)
        {
            Log.Information("Worker endpoint: {Worker} -> {Endpoint}", w.Name, w.Endpoint);
        }

        return 0;
    }

    private static int RunRegistry()
    {
        var regPath = FindRepoFile("config/ai_registry.json");
        if (regPath is null)
        {
            Log.Error("Unable to locate config/ai_registry.json");
            return 1;
        }

        var reg = AiRegistryLoader.LoadFromFile(regPath);
        Log.Information("AI Registry Providers ({Count}):", reg.Providers.Count);
        foreach (var p in reg.Providers)
        {
            Log.Information("  - {Id} ({Category}, privacy={Privacy}, auth={Auth})", p.Id, p.Category, p.PrivacyTier, p.AuthMethod);
        }

        Log.Information("Routing Profiles ({Count}):", reg.RoutingProfiles.Count);
        foreach (var (role, prof) in reg.RoutingProfiles)
        {
            Log.Information("  - {Role}: primary={Provider}/{Model}, maxFirstTokenMs={Latency}",
                role, prof.Primary.Provider, prof.Primary.Model, prof.MaxFirstTokenMs);
        }

        return 0;
    }

    private static async Task<int> RunDemoAsync()
    {
        var regPath = FindRepoFile("config/ai_registry.json");
        var reg = regPath is not null
            ? AiRegistryLoader.LoadFromFile(regPath)
            : throw new FileNotFoundException("config/ai_registry.json is required for demo.");

        using var db = new SqliteMemoryDatabase(":memory:");
        db.InitializeSchema();
        var episodic = new SqliteEpisodicMemoryStore(db);
        var semantic = new SqliteSemanticMemoryStore(db);
        var procedural = new SqliteProceduralMemoryStore(db);
        var prospective = new SqliteProspectiveMemoryStore(db);
        var sensory = new InMemorySensoryBuffer();
        var working = new InMemoryWorkingMemoryStore();
        var retriever = new HybridMemoryRetriever(episodic, semantic, procedural, prospective);
        var consolidator = new SessionMemoryConsolidator(working, episodic);
        var tools = new AionaToolRegistry(new SpeakerToolPolicyEvaluator());
        tools.Register(new SystemDiagnosticsTool());
        tools.Register(new RegisterSpeakerTool());

        await using var brain = new AionaBrainEngine(
            new BrainOptions(),
            new OfflineEchoChatClient(),
            new RegistryLlmRouter(reg),
            sensory,
            working,
            retriever,
            consolidator,
            tools,
            new InMemoryTtsWorker());

        var speaker = new SpeakerIdentity("dirk", "Dirk", 0.84, 0.12, SpeakerTrustLevel.Verified, DateTimeOffset.UtcNow);
        var reply = await brain.HandleWakewordAsync("aiona", "aiona", 0.95, trailingUtterance: "Hey Aiona, how is the weather today?", speaker: speaker);
        Log.Information("Demo reply ({Language}, {DurationMs}ms): {Reply}", reply?.Language, reply?.DurationMs, reply?.ReplyText);
        await brain.SetModeAsync(BrainMode.Standby, "demo finished");
        return 0;
    }

    private static int PrintUsage()
    {
        Log.Information("Usage: Aiona [doctor | registry | demo]");
        return 0;
    }

    private static string? FindRepoFile(string relPath)
    {
        var dir = new DirectoryInfo(Environment.CurrentDirectory);
        for (var i = 0; i < 6 && dir is not null; i++)
        {
            var candidate = Path.Combine(dir.FullName, relPath);
            if (File.Exists(candidate)) return candidate;
            dir = dir.Parent;
        }

        var baseCandidate = Path.Combine(AppContext.BaseDirectory, relPath);
        return File.Exists(baseCandidate) ? baseCandidate : null;
    }
}
