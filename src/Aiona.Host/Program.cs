using System.Text.Json;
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

public static class Program
{
    public static async Task Main(string[] args)
    {
        AionaBanner.Print();
        AionaLogging.ConfigureGlobalLogger();
        try
        {
            var repoRoot = ResolveRepoRoot();
            var registryPath = ResolveExistingPath("config/ai_registry.json", repoRoot);
            var brainCfgRel = File.Exists(Path.Combine(repoRoot, "config", "aiona.json"))
                ? "config/aiona.json"
                : "config/ui.json";
            var brainCfgPath = ResolveExistingPath(brainCfgRel, repoRoot) ?? Path.GetFullPath(brainCfgRel);
            var options = AiRegistryLoader.LoadBrainOptionsOrDefault(brainCfgPath);
            var registry = registryPath is not null
                ? AiRegistryLoader.LoadFromFile(registryPath)
                : new AiRegistryDocument("1.0.0", "empty", "", [], [], [], []);

            var builder = WebApplication.CreateSlimBuilder(args);
            builder.Logging.ClearProviders();
            builder.Logging.AddSerilog(Log.Logger, dispose: false);
            builder.Services.ConfigureHttpJsonOptions(o =>
                o.SerializerOptions.TypeInfoResolverChain.Insert(0, AionaHostJsonContext.Default));

            var audioArchiveOptions = options.AudioArchive ?? new AudioArchiveOptions();
            var aiArchiveOptions = options.AiArchive ?? new AiArchiveOptions();

            builder.Services.AddSingleton(options);
            builder.Services.AddSingleton(audioArchiveOptions);
            builder.Services.AddSingleton(aiArchiveOptions);
            builder.Services.AddSingleton(registry);
            builder.Services.AddSingleton<IServiceOptions>(new BrainServiceOptions(brainCfgPath));

            var sqlitePath = Path.IsPathRooted(options.SqliteMemoryPath)
                ? options.SqliteMemoryPath
                : Path.Combine(repoRoot, options.SqliteMemoryPath);
            var db = new SqliteMemoryDatabase(sqlitePath);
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
            var hostPlatform = PlatformEnvironmentInfo.Detect();
            var hostPythonPath = Path.Combine(repoRoot, hostPlatform.DefaultWorkerPythonRelativePath);
            var speakerServiceDir = Path.Combine(repoRoot, "services", "speaker");
            if (File.Exists(hostPythonPath) && Directory.Exists(speakerServiceDir))
            {
                builder.Services.AddSingleton<ISpeakerEnrollmentExecutor>(sp =>
                    new PythonSpeakerEnrollmentExecutor(
                        repoRoot,
                        hostPythonPath,
                        onProfilesChanged: () =>
                        {
                            if (sp.GetService<IWakewordWorker>() is PythonWakewordWorker pyWake)
                            {
                                _ = pyWake.ReloadSpeakerProfilesAsync();
                            }
                        }));
            }

            builder.Services.AddSingleton<IToolRegistry>(sp =>
            {
                var reg = new AionaToolRegistry(sp.GetRequiredService<IToolPolicyEvaluator>());
                reg.Register(new SystemDiagnosticsTool());
                reg.Register(new ForgetRecentMemoriesTool(sp.GetRequiredService<IEpisodicMemoryStore>()));
                reg.Register(new ScheduleReminderTool(sp.GetRequiredService<IProspectiveMemoryStore>()));
                var profilesPath = Path.Combine(repoRoot, "models", "speaker", "profiles.json");
                var recordingsDir = Path.Combine(repoRoot, "models", "speaker", "recordings");
                var speakerToolOptions = new RegisterSpeakerToolOptions(
                    ProfilesPath: profilesPath,
                    RecordingsDirectory: recordingsDir,
                    DefaultLanguage: "en");
                reg.Register(new RegisterSpeakerTool(
                    speakerToolOptions,
                    sp.GetService<ISpeakerEnrollmentExecutor>()));
                reg.Register(new ListSpeakersTool(speakerToolOptions));
                return reg;
            });

            builder.Services.AddSingleton<IWorkerSupervisor>(_ => new CrossPlatformWorkerSupervisor());
            builder.Services.AddSingleton(sp =>
            {
                var env = sp.GetRequiredService<IHostEnvironment>();
                return new AiArchiveStore(
                    aiArchiveOptions,
                    repoRoot,
                    environmentName: env.EnvironmentName,
                    isDevelopment: env.IsDevelopment());
            });
            builder.Services.AddSingleton<ITtsWorker>(sp =>
            {
                var env = sp.GetRequiredService<IHostEnvironment>();
                var platform = PlatformEnvironmentInfo.Detect();
                var pythonPath = Path.Combine(repoRoot, platform.DefaultWorkerPythonRelativePath);
                var ttsServiceDir = Path.Combine(repoRoot, "services", "tts");
                var aiArchive = sp.GetRequiredService<AiArchiveStore>();

                if (options.TtsEnabled && File.Exists(pythonPath) && Directory.Exists(ttsServiceDir))
                {
                    var archiveTts = audioArchiveOptions.IsActive(env.IsDevelopment())
                                     && audioArchiveOptions.CaptureTts;
                    return new PythonTtsWorker(
                        new TtsWorkerOptions(
                            RepoRoot: repoRoot,
                            PythonExecutablePath: pythonPath,
                            DefaultVoice: options.TtsVoice,
                            ArchiveAudio: archiveTts,
                            ArchiveDirectory: audioArchiveOptions.ArchiveDirectory,
                            EnvironmentName: env.EnvironmentName,
                            NodeId: options.NodeId,
                            Room: options.Room),
                        sp.GetRequiredService<IWorkerSupervisor>(),
                        aiArchive: aiArchive);
                }

                Log.Information(
                    "Using in-memory TTS worker (enabled={Enabled}, pythonExists={PythonExists}).",
                    options.TtsEnabled,
                    File.Exists(pythonPath));
                return new InMemoryTtsWorker(aiArchive);
            });
            var effectiveSttModel = options.SttModel;
            if (SttModelHelper.IsCloudSttModel(effectiveSttModel) && !options.AllowCloudFallback)
            {
                Log.Warning(
                    "Configured STT model {SttModel} requires external cloud access, but AllowCloudFallback is false; falling back to local whisper-base.",
                    effectiveSttModel);
                effectiveSttModel = "whisper-base";
            }

            builder.Services.AddSingleton<ISttWorker>(sp =>
            {
                var supervisor = sp.GetRequiredService<IWorkerSupervisor>();
                if (GeminiSttWorker.IsGeminiSttModel(effectiveSttModel))
                {
                    return new GeminiSttWorker(
                        new GeminiSttOptions(ModelId: effectiveSttModel),
                        supervisor);
                }

                return new OpenAiSttWorker(
                    sp.GetRequiredService<HttpClient>(),
                    new OpenAiSttOptions(
                        ModelId: OpenAiSttWorker.IsOpenAiSttModel(effectiveSttModel)
                            ? effectiveSttModel
                            : "gpt-transcribe"),
                    supervisor);
            });
            builder.Services.AddSingleton(sp =>
            {
                var env = sp.GetRequiredService<IHostEnvironment>();
                return new WakewordAudioArchiveStore(
                    audioArchiveOptions,
                    repoRoot,
                    environmentName: env.EnvironmentName,
                    isDevelopment: env.IsDevelopment());
            });
            builder.Services.AddSingleton<IWakewordWorker>(sp =>
            {
                var env = sp.GetRequiredService<IHostEnvironment>();
                var platform = PlatformEnvironmentInfo.Detect();
                var pythonPath = Path.Combine(repoRoot, platform.DefaultWorkerPythonRelativePath);
                var wakewordServiceDir = Path.Combine(repoRoot, "services", "wakeword");

                if (options.WakewordEnabled && File.Exists(pythonPath) && Directory.Exists(wakewordServiceDir))
                {
                    var archiveActive = audioArchiveOptions.IsActive(env.IsDevelopment())
                                        && (audioArchiveOptions.CaptureWakewordMatches || audioArchiveOptions.CaptureUtterances);
                    var workerOpts = new WakewordWorkerOptions(
                        RepoRoot: repoRoot,
                        PythonExecutablePath: pythonPath,
                        ModelNameOrPath: options.WakewordModel,
                        Threshold: options.WakewordThreshold,
                        DebounceSeconds: options.WakewordDebounceSeconds,
                        NodeId: options.NodeId,
                        Room: options.Room,
                        ArchiveAudio: archiveActive,
                        ArchiveDirectory: audioArchiveOptions.ArchiveDirectory,
                        ArchivePreRollSeconds: audioArchiveOptions.WakewordPreRollSeconds,
                        EnvironmentName: env.EnvironmentName,
                        IdentifySpeakerOnWakeword: options.IdentifySpeakerOnWakeword,
                        SpeakerModel: options.SpeakerModel,
                        SpeakerThreshold: options.SpeakerThreshold,
                        SpeakerMinMargin: options.SpeakerMinMargin,
                        ContinuousListeningAfterWakeword: options.ContinuousListeningAfterWakeword,
                        SttModel: effectiveSttModel,
                        SttLanguageCandidates: options.SttLanguageCandidates,
                        MinSpeechSeconds: options.SttMinSpeechSeconds,
                        MinSilenceSeconds: options.SttMinSilenceSeconds,
                        MaxUtteranceSeconds: options.SttMaxUtteranceSeconds,
                        ArchiveUtterances: audioArchiveOptions.CaptureUtterances,
                        InactivityTimeoutSeconds: options.InactivityTimeoutSeconds);
                    return new PythonWakewordWorker(workerOpts, sp.GetRequiredService<IWorkerSupervisor>());
                }

                Log.Information(
                    "Using in-memory wakeword/STT worker (enabled={Enabled}, pythonExists={PythonExists}); trigger via POST /api/wakeword.",
                    options.WakewordEnabled,
                    File.Exists(pythonPath));
                return new InMemoryWakewordWorker(options.WakewordModel);
            });
            builder.Services.AddSingleton<IContinuousVoiceWorker>(sp =>
                (IContinuousVoiceWorker)sp.GetRequiredService<IWakewordWorker>());
            builder.Services.AddSingleton<IAionaBrain, AionaBrainEngine>();
            builder.Services.AddSingleton<IVoiceTranscriptHandler, SpeakerRegistrationVoiceTranscriptHandler>();

            builder.Services.AddHostedService<WorkerSupervisorHostedService>();
            builder.Services.AddHostedService<BrainInactivityMonitorWorker>();
            builder.Services.AddHostedService<WakewordActivationHostedService>();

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
            app.MapPost("/api/mode", async (ModeRequest req, IAionaBrain brain, IContinuousVoiceWorker voiceWorker, CancellationToken ct) =>
            {
                var mode = Enum.TryParse<BrainMode>(req.Mode, ignoreCase: true, out var m)
                    ? m
                    : BrainMode.Standby;
                var snap = await brain.SetModeAsync(mode, "http api", ct);
                await voiceWorker.SetListeningModeAsync(mode, ct);
                return Results.Ok(snap);
            });
            app.MapPost("/api/chat", async (ChatRequest req, IAionaBrain brain, CancellationToken ct) =>
                Results.Ok(await brain.SubmitTextPromptAsync(req.Text, languageHint: req.Language, cancellationToken: ct)));
            app.MapPost("/api/wakeword", async (
                WakewordRequest? req,
                IAionaBrain brain,
                IWakewordWorker wakeword,
                IContinuousVoiceWorker voiceWorker,
                WakewordAudioArchiveStore archiveStore,
                CancellationToken ct) =>
            {
                var phrase = string.IsNullOrWhiteSpace(req?.Phrase) ? options.WakewordModel : req.Phrase.Trim();
                var modelId = string.IsNullOrWhiteSpace(req?.ModelId) ? options.WakewordModel : req.ModelId.Trim();
                var score = req is { Score: > 0 } ? req.Score : 1.0;
                var nodeId = string.IsNullOrWhiteSpace(req?.NodeId) ? options.NodeId : req.NodeId.Trim();
                var room = string.IsNullOrWhiteSpace(req?.Room) ? options.Room : req.Room.Trim();
                var now = DateTimeOffset.UtcNow;

                SpeakerIdentity? speaker = null;
                if (!string.IsNullOrWhiteSpace(req?.SpeakerId))
                {
                    var verified = req.SpeakerVerified ?? !req.SpeakerId.Equals("guest", StringComparison.OrdinalIgnoreCase);
                    var displayName = string.IsNullOrWhiteSpace(req.SpeakerName) ? req.SpeakerId.Trim() : req.SpeakerName.Trim();
                    speaker = new SpeakerIdentity(
                        req.SpeakerId.Trim(),
                        displayName,
                        req.SpeakerConfidence ?? 1.0,
                        req.SpeakerMargin ?? 1.0,
                        verified ? SpeakerTrustLevel.Verified : SpeakerTrustLevel.Guest,
                        now);
                }

                await wakeword.ResetAsync(ct);
                await archiveStore.RecordWakewordMatchAsync(
                    new WakewordDetectionEvent(modelId, phrase, score, nodeId, room, now, Speaker: speaker),
                    options,
                    source: "http_api",
                    speakerId: speaker?.SpeakerId,
                    cancellationToken: ct);
                var turn = await brain.HandleWakewordAsync(
                    modelId,
                    phrase,
                    score,
                    nodeId,
                    room,
                    trailingUtterance: req?.TrailingUtterance,
                    speaker: speaker,
                    cancellationToken: ct);
                await voiceWorker.SetListeningModeAsync(BrainMode.ActiveListening, ct);
                return Results.Ok(new WakewordActivationResponse(brain.GetSnapshot(), turn));
            });
            app.MapPost("/api/stt/transcript", async (
                SttTranscriptHttpRequest req,
                IAionaBrain brain,
                WakewordAudioArchiveStore archiveStore,
                IVoiceTranscriptHandler transcriptHandler,
                CancellationToken ct) =>
            {
                var now = DateTimeOffset.UtcNow;
                var nodeId = string.IsNullOrWhiteSpace(req.NodeId) ? options.NodeId : req.NodeId.Trim();
                var room = string.IsNullOrWhiteSpace(req.Room) ? options.Room : req.Room.Trim();
                SpeakerIdentity? speaker = null;
                if (!string.IsNullOrWhiteSpace(req.SpeakerId))
                {
                    var verified = req.SpeakerVerified ?? !req.SpeakerId.Equals("guest", StringComparison.OrdinalIgnoreCase);
                    var displayName = string.IsNullOrWhiteSpace(req.SpeakerName) ? req.SpeakerId.Trim() : req.SpeakerName.Trim();
                    speaker = new SpeakerIdentity(
                        req.SpeakerId.Trim(),
                        displayName,
                        req.SpeakerConfidence ?? 1.0,
                        req.SpeakerMargin ?? 1.0,
                        verified ? SpeakerTrustLevel.Verified : SpeakerTrustLevel.Guest,
                        now);
                }

                var sttEvent = new SttTranscriptEvent(
                    Text: req.Text,
                    DetectedLanguage: string.IsNullOrWhiteSpace(req.Language) ? "en" : req.Language.Trim().ToLowerInvariant(),
                    DurationMs: req.DurationMs,
                    InferenceMs: 0,
                    NodeId: nodeId,
                    Room: room,
                    CapturedAtUtc: now,
                    Speaker: speaker);

                await archiveStore.RecordUtteranceMatchAsync(sttEvent, options, source: "http_api", cancellationToken: ct);
                var turn = await transcriptHandler.HandleTranscriptAsync(sttEvent, ct);
                return Results.Ok(new WakewordActivationResponse(brain.GetSnapshot(), turn));
            });
            app.MapPost("/api/stt/transcribe", async (
                HttpRequest request,
                ISttWorker sttWorker,
                WakewordAudioArchiveStore archiveStore,
                IVoiceTranscriptHandler transcriptHandler,
                CancellationToken ct) =>
            {
                if (!options.AllowCloudFallback && sttWorker is OpenAiSttWorker or GeminiSttWorker)
                {
                    return Results.Text(
                        "Cloud STT is disabled (AllowCloudFallback=false).",
                        statusCode: StatusCodes.Status403Forbidden);
                }

                const int maxWavBytes = 25 * 1024 * 1024;
                using var buffer = new MemoryStream();
                if (request.HasFormContentType)
                {
                    var form = await request.ReadFormAsync(ct);
                    var file = form.Files.GetFile("file") ?? form.Files.FirstOrDefault();
                    if (file is null || file.Length <= 0)
                    {
                        return Results.Text("Multipart upload requires a non-empty 'file' WAV payload.", statusCode: StatusCodes.Status400BadRequest);
                    }

                    if (file.Length > maxWavBytes)
                    {
                        return Results.Text("WAV payload exceeds 25 MiB limit.", statusCode: StatusCodes.Status413PayloadTooLarge);
                    }

                    await using var stream = file.OpenReadStream();
                    await stream.CopyToAsync(buffer, ct);
                }
                else
                {
                    await request.Body.CopyToAsync(buffer, ct);
                    if (buffer.Length == 0)
                    {
                        return Results.Text("Request body must contain a RIFF/WAVE payload.", statusCode: StatusCodes.Status400BadRequest);
                    }

                    if (buffer.Length > maxWavBytes)
                    {
                        return Results.Text("WAV payload exceeds 25 MiB limit.", statusCode: StatusCodes.Status413PayloadTooLarge);
                    }
                }

                if (!PcmWavEncoder.TryDecodePcm16Wav(buffer.ToArray(), out var monoSamples, out var sampleRate, out var wavError))
                {
                    return Results.Text(wavError ?? "Invalid WAV payload.", statusCode: StatusCodes.Status400BadRequest);
                }

                var pcm16k = sampleRate == 16000
                    ? monoSamples
                    : PcmWavEncoder.ResampleMonoLinear(monoSamples, sampleRate, 16000);

                var languageHint = request.Query["language"].FirstOrDefault();
                var submit = bool.TryParse(request.Query["submit"].FirstOrDefault(), out var submitFlag) && submitFlag;

                var result = await sttWorker.TranscribeAsync(pcm16k, languageHint, ct);
                if (submit && !string.IsNullOrWhiteSpace(result.Text))
                {
                    var sttEvent = new SttTranscriptEvent(
                        Text: result.Text,
                        DetectedLanguage: result.DetectedLanguage,
                        DurationMs: result.DurationMs,
                        InferenceMs: 0,
                        NodeId: options.NodeId,
                        Room: options.Room,
                        CapturedAtUtc: DateTimeOffset.UtcNow);
                    var archiveSource = sttWorker is GeminiSttWorker ? "gemini_stt_http" : "openai_stt_http";
                    await archiveStore.RecordUtteranceMatchAsync(sttEvent, options, source: archiveSource, cancellationToken: ct);
                    await transcriptHandler.HandleTranscriptAsync(sttEvent, ct);
                }

                return Results.Ok(result);
            });
            app.MapPost("/api/speaker/register", async (
                SpeakerRegisterHttpRequest? req,
                IAionaBrain brain,
                IToolRegistry tools,
                CancellationToken ct) =>
            {
                var snapshot = brain.GetSnapshot();
                var payload = new SpeakerRegisterHttpRequest(
                    Name: req?.Name,
                    SpeakerId: req?.SpeakerId,
                    Language: string.IsNullOrWhiteSpace(req?.Language) ? "en" : req.Language,
                    AudioFiles: req?.AudioFiles,
                    CaptureLive: req?.CaptureLive ?? false,
                    Samples: req?.Samples);
                var argsJson = JsonSerializer.Serialize(payload, AionaHostJsonContext.Default.SpeakerRegisterHttpRequest);
                var ctx = new ToolExecutionContext(
                    TurnId: $"reg_{Guid.NewGuid().ToString("N")[..8]}",
                    SessionId: "api",
                    Room: options.Room,
                    Speaker: snapshot.CurrentSpeaker);
                var result = await tools.ExecuteAsync("aiona.speaker.register", argsJson, ctx, ct);
                return Results.Ok(result);
            });
            app.MapGet("/api/speaker/list", async (
                string? language,
                IAionaBrain brain,
                IToolRegistry tools,
                CancellationToken ct) =>
            {
                var snapshot = brain.GetSnapshot();
                var payload = new SpeakerListHttpRequest(string.IsNullOrWhiteSpace(language) ? "en" : language);
                var argsJson = JsonSerializer.Serialize(payload, AionaHostJsonContext.Default.SpeakerListHttpRequest);
                var ctx = new ToolExecutionContext(
                    TurnId: $"lst_{Guid.NewGuid().ToString("N")[..8]}",
                    SessionId: "api",
                    Room: options.Room,
                    Speaker: snapshot.CurrentSpeaker);
                var result = await tools.ExecuteAsync("aiona.speaker.list", argsJson, ctx, ct);
                return Results.Ok(result);
            });
            app.MapPost("/api/speaker/reload", async (IWakewordWorker wakeword, CancellationToken ct) =>
            {
                if (wakeword is PythonWakewordWorker pythonWakeword)
                {
                    await pythonWakeword.ReloadSpeakerProfilesAsync(ct);
                }

                return Results.Ok(brainStateOrOk(wakeword));
                static HostHealthDto brainStateOrOk(IWakewordWorker _)
                {
                    var p = PlatformEnvironmentInfo.Detect();
                    return new HostHealthDto("reloaded", p.Platform.ToString(), p.Architecture.ToString(), p.IsRaspberryPi, 0, 1);
                }
            });
            app.MapGet("/api/audio-archive", (WakewordAudioArchiveStore archiveStore) =>
                Results.Ok(archiveStore.GetStatus()));
            app.MapGet("/api/audio-archive/recent", (int? limit, WakewordAudioArchiveStore archiveStore) =>
                Results.Ok(archiveStore.ListRecent(Math.Clamp(limit ?? 20, 1, 100))));
            app.MapGet("/api/ai-archive", (AiArchiveStore aiArchiveStore) =>
                Results.Ok(aiArchiveStore.GetStatus()));
            app.MapGet("/api/ai-archive/recent", (int? limit, AiArchiveStore aiArchiveStore) =>
                Results.Ok(aiArchiveStore.ListRecent(Math.Clamp(limit ?? 20, 1, 100))));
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

            var archiveStore = app.Services.GetRequiredService<WakewordAudioArchiveStore>();
            var aiArchiveStore = app.Services.GetRequiredService<AiArchiveStore>();
            Log.Information(
                "Aiona.Host (.NET 10 NativeAOT) starting on {Platform} (Env={Environment}, AudioArchiveActive={AudioArchiveActive}, AiArchiveActive={AiArchiveActive})",
                PlatformEnvironmentInfo.Detect().Platform,
                app.Environment.EnvironmentName,
                archiveStore.IsActive,
                aiArchiveStore.IsActive);
            await app.RunAsync();
        }
        finally
        {
            await Log.CloseAndFlushAsync();
        }
    }

    private static string? ResolveExistingPath(string relPath, string repoRoot)
    {
        var candidates = new[]
        {
            Path.GetFullPath(relPath),
            Path.GetFullPath(Path.Combine(repoRoot, relPath)),
            Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, relPath))
        };
        return candidates.FirstOrDefault(File.Exists);
    }

    private static string ResolveRepoRoot()
    {
        foreach (var start in new[] { Environment.CurrentDirectory, AppContext.BaseDirectory })
        {
            var dir = new DirectoryInfo(start);
            for (var i = 0; i < 6 && dir is not null; i++)
            {
                if (Directory.Exists(Path.Combine(dir.FullName, "services", "wakeword"))
                    || File.Exists(Path.Combine(dir.FullName, "config", "ai_registry.json")))
                {
                    return dir.FullName;
                }

                dir = dir.Parent;
            }
        }

        return Environment.CurrentDirectory;
    }
}
