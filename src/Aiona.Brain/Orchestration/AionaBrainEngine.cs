using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Text.RegularExpressions;
using System.Threading.Channels;
using Aiona.Brain.Abstractions;
using Aiona.Core.Config;
using Aiona.Core.Domain;
using Aiona.Llm.Abstractions;
using Aiona.Llm.Pipeline;
using Aiona.Memory.Abstractions;
using Aiona.Tools.Abstractions;
using Aiona.Workers.Contracts;
using Serilog;

namespace Aiona.Brain.Orchestration;

/// <summary>Central stateful coordinator connecting wakeword, speaker ID, memory, LLM, tools, and TTS.</summary>
public sealed partial class AionaBrainEngine : IAionaBrain
{
    private readonly BrainOptions _options;
    private readonly IAionaChatClient _chatClient;
    private readonly ILlmRouter _router;
    private readonly ISensoryBuffer _sensory;
    private readonly IWorkingMemoryStore _working;
    private readonly IMemoryRetriever _retriever;
    private readonly IMemoryConsolidator _consolidator;
    private readonly IToolRegistry _tools;
    private readonly ITtsWorker _tts;
    private readonly ILogger _log = Log.ForContext<AionaBrainEngine>();

    private readonly object _gate = new();
    private readonly Channel<BrainStateSnapshot> _stateChannel = Channel.CreateBounded<BrainStateSnapshot>(
        new BoundedChannelOptions(64) { FullMode = BoundedChannelFullMode.DropOldest });

    private BrainMode _mode;
    private ActivityPhase _phase;
    private SpeakerIdentity _currentSpeaker = SpeakerIdentity.AnonymousGuest();
    private CoronaTelemetry _corona = new(0.0, -120.0, new float[24], false);
    private DateTimeOffset _lastActivityUtc = DateTimeOffset.UtcNow;
    private string _sessionId = NewSessionId();
    private CancellationTokenSource? _activeTurnCts;

    public ChannelReader<BrainStateSnapshot> StateStream => _stateChannel.Reader;

    public AionaBrainEngine(
        BrainOptions options,
        IAionaChatClient chatClient,
        ILlmRouter router,
        ISensoryBuffer sensory,
        IWorkingMemoryStore working,
        IMemoryRetriever retriever,
        IMemoryConsolidator consolidator,
        IToolRegistry tools,
        ITtsWorker tts)
    {
        _options = options;
        _chatClient = chatClient;
        _router = router;
        _sensory = sensory;
        _working = working;
        _retriever = retriever;
        _consolidator = consolidator;
        _tools = tools;
        _tts = tts;
        _mode = options.StartInStandby ? BrainMode.Standby : BrainMode.ActiveListening;
        _phase = _mode == BrainMode.Standby ? ActivityPhase.Idle : ActivityPhase.Listening;
    }

    public BrainStateSnapshot GetSnapshot()
    {
        lock (_gate)
        {
            double? remaining = null;
            if (_mode != BrainMode.Standby && _mode != BrainMode.Registering)
            {
                var elapsed = (DateTimeOffset.UtcNow - _lastActivityUtc).TotalSeconds;
                remaining = Math.Max(0.0, _options.InactivityTimeoutSeconds - elapsed);
            }

            return new BrainStateSnapshot(
                Title: "Aiona Brain (.NET 10)",
                Mode: _mode,
                Phase: _phase,
                InactivityTimeoutSeconds: _options.InactivityTimeoutSeconds,
                InactivityRemainingSeconds: remaining,
                WakewordModel: _options.WakewordModel,
                ActiveOllamaModel: _options.PrimaryOllamaModel,
                ActiveTtsVoice: _options.TtsVoice,
                CurrentSpeaker: _currentSpeaker,
                Corona: _corona,
                TimestampUtc: DateTimeOffset.UtcNow);
        }
    }

    public void TouchActivity(string reason = "speech")
    {
        lock (_gate)
        {
            if (_mode != BrainMode.Standby)
            {
                _lastActivityUtc = DateTimeOffset.UtcNow;
            }
        }
    }

    public async Task<BrainStateSnapshot> SetModeAsync(
        BrainMode mode,
        string reason = "manual",
        CancellationToken cancellationToken = default)
    {
        string? archiveSession = null;
        SpeakerIdentity? archiveSpeaker = null;

        lock (_gate)
        {
            if (_mode == mode)
            {
                if (mode != BrainMode.Standby) _lastActivityUtc = DateTimeOffset.UtcNow;
                return GetSnapshot();
            }

            if (mode == BrainMode.Standby)
            {
                archiveSession = _sessionId;
                archiveSpeaker = _currentSpeaker;
                _sessionId = NewSessionId();
                _mode = BrainMode.Standby;
                _phase = ActivityPhase.Idle;
            }
            else
            {
                _mode = mode;
                _phase = mode == BrainMode.Registering ? ActivityPhase.Registering : ActivityPhase.Listening;
                _lastActivityUtc = DateTimeOffset.UtcNow;
            }
        }

        _log.Information("Brain transitioned to {Mode} ({Reason})", mode, reason);
        if (archiveSession is not null && archiveSpeaker is not null)
        {
            await _consolidator.ConsolidateSessionAsync(archiveSession, archiveSpeaker, cancellationToken);
        }

        var snap = PublishState();
        return snap;
    }

    public async Task<TurnResponse?> HandleWakewordAsync(
        string modelId,
        string phrase,
        double score,
        string nodeId = "local",
        string room = "default",
        string? trailingUtterance = null,
        SpeakerIdentity? speaker = null,
        CancellationToken cancellationToken = default)
    {
        _sensory.Push(new SensoryEvent("wakeword", nodeId, room, speaker?.SpeakerId, score, phrase, DateTimeOffset.UtcNow));
        if (speaker is not null)
        {
            lock (_gate) _currentSpeaker = speaker;
        }

        await SetModeAsync(BrainMode.ActiveListening, $"wake word '{phrase}' ({score:F2})", cancellationToken);
        if (string.IsNullOrWhiteSpace(trailingUtterance))
        {
            return null;
        }

        var cleaned = StripLeadingWakeword(trailingUtterance, phrase);
        if (string.IsNullOrWhiteSpace(cleaned))
        {
            return null;
        }

        var detectedLang = DetectLanguage(cleaned);
        var ctx = new TurnContext(
            TurnId: $"turn_{Guid.NewGuid().ToString("N")[..8]}",
            SessionId: _sessionId,
            NodeId: nodeId,
            Room: room,
            Language: detectedLang,
            Utterance: cleaned,
            Speaker: speaker ?? _currentSpeaker,
            IsVoiceTurn: true,
            ReceivedAtUtc: DateTimeOffset.UtcNow);
        return await HandleTurnAsync(ctx, cancellationToken);
    }

    public Task<TurnResponse> SubmitTextPromptAsync(
        string text,
        SpeakerIdentity? speaker = null,
        string? languageHint = null,
        CancellationToken cancellationToken = default)
    {
        var cleaned = StripLeadingWakeword(text, _options.WakewordModel);
        var lang = !string.IsNullOrWhiteSpace(languageHint) ? languageHint : DetectLanguage(cleaned);
        var spk = speaker ?? _currentSpeaker;
        var ctx = new TurnContext(
            TurnId: $"turn_{Guid.NewGuid().ToString("N")[..8]}",
            SessionId: _sessionId,
            NodeId: "ui",
            Room: "default",
            Language: lang,
            Utterance: string.IsNullOrWhiteSpace(cleaned) ? text.Trim() : cleaned,
            Speaker: spk,
            IsVoiceTurn: false,
            ReceivedAtUtc: DateTimeOffset.UtcNow);
        return HandleTurnAsync(ctx, cancellationToken);
    }

    public async Task<TurnResponse?> SubmitVoiceTranscriptAsync(
        string transcript,
        string? detectedLanguage = null,
        SpeakerIdentity? speaker = null,
        string nodeId = "local",
        string room = "default",
        CancellationToken cancellationToken = default)
    {
        if (string.IsNullOrWhiteSpace(transcript))
        {
            return null;
        }

        SpeakerIdentity resolvedSpeaker;
        string sessionId;
        lock (_gate)
        {
            if (_mode == BrainMode.Standby)
            {
                _log.Debug("Ignored voice transcript while in Standby mode.");
                return null;
            }

            if (speaker is not null)
            {
                _currentSpeaker = speaker;
            }

            resolvedSpeaker = speaker ?? _currentSpeaker;
            sessionId = _sessionId;
            _lastActivityUtc = DateTimeOffset.UtcNow;
        }

        var cleaned = StripLeadingWakeword(transcript, _options.WakewordModel);
        if (string.IsNullOrWhiteSpace(cleaned))
        {
            _log.Debug("Ignored wakeword-only STT transcript '{Transcript}'.", transcript);
            return null;
        }

        _sensory.Push(new SensoryEvent("stt", nodeId, room, resolvedSpeaker.SpeakerId, resolvedSpeaker.Confidence, cleaned, DateTimeOffset.UtcNow));
        var lang = !string.IsNullOrWhiteSpace(detectedLanguage)
            ? detectedLanguage.Trim().ToLowerInvariant()
            : DetectLanguage(cleaned);

        var ctx = new TurnContext(
            TurnId: $"turn_{Guid.NewGuid().ToString("N")[..8]}",
            SessionId: sessionId,
            NodeId: nodeId,
            Room: room,
            Language: lang,
            Utterance: cleaned,
            Speaker: resolvedSpeaker,
            IsVoiceTurn: true,
            ReceivedAtUtc: DateTimeOffset.UtcNow);
        return await HandleTurnAsync(ctx, cancellationToken);
    }

    public async Task<TurnResponse> HandleTurnAsync(TurnContext turn, CancellationToken cancellationToken = default)
    {
        var sw = Stopwatch.StartNew();
        CancellationTokenSource linkedCts;
        lock (_gate)
        {
            _activeTurnCts?.Cancel();
            _activeTurnCts?.Dispose();
            _activeTurnCts = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
            linkedCts = _activeTurnCts;
            _currentSpeaker = turn.Speaker;
            _mode = BrainMode.Thinking;
            _phase = ActivityPhase.Thinking;
            _lastActivityUtc = DateTimeOffset.UtcNow;
        }

        PublishState();
        var ct = linkedCts.Token;

        try
        {
            _working.UpdateScratchpad(turn.SessionId, turn.Speaker.SpeakerId, turn.Language, null);
            _working.AppendTurn(turn.SessionId, new WorkingTurn("user", turn.Speaker.DisplayName, turn.Language, turn.Utterance, turn.ReceivedAtUtc));

            var recall = await _retriever.RecallAsync(new MemoryRecallQuery(turn.Utterance, turn.Speaker, turn.Language), ct);
            var route = _router.ResolveRoute("chat", includesPrivateMemory: recall.Episodes.Count > 0 || recall.Facts.Count > 0, allowCloudFallback: _options.AllowCloudFallback);

            var session = _working.GetOrCreateSession(turn.SessionId);
            var relevantTools = _tools.SelectRelevant(turn.Utterance, _options.MaxToolsPerTurn);
            var sysPrompt = BuildSystemPrompt(turn, recall, relevantTools);

            var chatMessages = session.RecentTurns
                .TakeLast(_options.HistoryTurns)
                .Select(t => new ChatMessageDto(t.Role, t.Content))
                .ToList();

            var req = new LlmCompletionRequest(
                ModelId: route.Model.Id,
                SystemPrompt: sysPrompt,
                Messages: chatMessages,
                StripThinking: true,
                ToolNames: relevantTools.Select(t => t.Name).ToList());

            var fullText = new System.Text.StringBuilder();
            var executedTools = new List<string>();

            lock (_gate)
            {
                _mode = BrainMode.Speaking;
                _phase = ActivityPhase.Speaking;
            }
            PublishState();

            async IAsyncEnumerable<string> StreamSpeakableDeltas([EnumeratorCancellation] CancellationToken streamCt)
            {
                await foreach (var chunk in _chatClient.StreamAsync(req, streamCt))
                {
                    if (!string.IsNullOrEmpty(chunk.DeltaText))
                    {
                        fullText.Append(chunk.DeltaText);
                        yield return chunk.DeltaText;
                    }
                }
            }

            await foreach (var sentence in SentenceChunker.ChunkToSentencesAsync(StreamSpeakableDeltas(ct), ct))
            {
                var speakableSentence = Aiona.Llm.Clients.OllamaChatClient.SplitThinking(sentence, stripThinking: true).Speakable;
                if (string.IsNullOrWhiteSpace(speakableSentence)) continue;

                await _tts.SpeakAsync(
                    new TtsSpeakRequest(turn.TurnId, speakableSentence, _options.TtsVoice, turn.Language),
                    telemetry =>
                    {
                        lock (_gate) _corona = telemetry;
                        PublishState();
                    },
                    ct);
            }

            var finalContent = Aiona.Llm.Clients.OllamaChatClient.SplitThinking(fullText.ToString(), stripThinking: true).Speakable;
            _working.AppendTurn(turn.SessionId, new WorkingTurn("assistant", "Aiona", turn.Language, finalContent, DateTimeOffset.UtcNow));

            sw.Stop();
            _log.Information("Completed turn {TurnId} in {ElapsedMs}ms (lang={Language}, model={Model})",
                turn.TurnId, sw.ElapsedMilliseconds, turn.Language, route.Model.Id);

            return new TurnResponse(turn.TurnId, finalContent, turn.Language, route.Model.Id, executedTools, sw.ElapsedMilliseconds);
        }
        catch (OperationCanceledException)
        {
            sw.Stop();
            _log.Information("Turn {TurnId} cancelled (barge-in or caller abort)", turn.TurnId);
            return new TurnResponse(turn.TurnId, string.Empty, turn.Language, _options.PrimaryOllamaModel, [], sw.ElapsedMilliseconds, Cancelled: true);
        }
        finally
        {
            lock (_gate)
            {
                if (_mode != BrainMode.Standby)
                {
                    _mode = BrainMode.ActiveListening;
                    _phase = ActivityPhase.Listening;
                    _lastActivityUtc = DateTimeOffset.UtcNow;
                }
            }
            PublishState();
        }
    }

    public async Task TriggerBargeInAsync(CancellationToken cancellationToken = default)
    {
        CancellationTokenSource? cts;
        lock (_gate)
        {
            cts = _activeTurnCts;
        }

        if (cts is not null)
        {
            await cts.CancelAsync();
        }

        await _tts.StopAsync(cancellationToken);
        _log.Information("Barge-in triggered: cancelled active turn and stopped TTS");
    }

    public async Task<bool> CheckInactivityTimeoutAsync(DateTimeOffset nowUtc, CancellationToken cancellationToken = default)
    {
        bool expired;
        lock (_gate)
        {
            expired = _mode == BrainMode.ActiveListening
                      && (nowUtc - _lastActivityUtc).TotalSeconds >= _options.InactivityTimeoutSeconds;
        }

        if (!expired) return false;
        await SetModeAsync(BrainMode.Standby, $"{_options.InactivityTimeoutSeconds:0}s inactivity timeout", cancellationToken);
        return true;
    }

    public static string StripLeadingWakeword(string input, string wakePhrase)
    {
        if (string.IsNullOrWhiteSpace(input)) return string.Empty;
        var escaped = Regex.Escape(wakePhrase.Trim());
        var pattern = $@"^\s*(?:(?:hey|hi|ok|okay|hallo|hello)[\s,.:!?-]*)?{escaped}(?:[\s,.:!?-]+|$)";
        return Regex.Replace(input.Trim(), pattern, string.Empty, RegexOptions.IgnoreCase).Trim();
    }

    public static string DetectLanguage(string text)
    {
        if (string.IsNullOrWhiteSpace(text)) return "en";
        var lower = text.ToLowerInvariant();
        if (lower.Any(c => c is 'ä' or 'ö' or 'ü' or 'ß')) return "de";
        string[] deMarkers = ["ich", "wie", "ist", "das", "der", "die", "und", "bitte", "hallo", "guten", "kannst", "mir", "heute", "morgen"];
        string[] enMarkers = ["the", "is", "are", "what", "how", "please", "hello", "good", "can", "you", "today", "tomorrow", "weather", "with"];
        var deScore = deMarkers.Count(w => Regex.IsMatch(lower, $@"\b{w}\b"));
        var enScore = enMarkers.Count(w => Regex.IsMatch(lower, $@"\b{w}\b"));
        return deScore > enScore ? "de" : "en";
    }

    private string BuildSystemPrompt(TurnContext turn, MemoryRecallResult recall, IReadOnlyList<ToolDescriptor> tools)
    {
        var langName = turn.Language == "en" ? "English" : "German";
        var parts = new List<string>
        {
            $"You are Aiona. Respond strictly in {langName} ({turn.Language}) in concise, natural spoken sentences.",
            $"Active speaker: {turn.Speaker.DisplayName} (trust={turn.Speaker.TrustLevel})."
        };

        if (recall.Facts.Count > 0)
        {
            parts.Add("Known facts: " + string.Join("; ", recall.Facts.Select(f => $"{f.Subject} {f.Predicate} {f.ObjectValue}")));
        }

        if (recall.Episodes.Count > 0)
        {
            parts.Add("Recent relevant episodes: " + string.Join(" | ", recall.Episodes.Select(e => e.Summary)));
        }

        if (recall.DueIntentions.Count > 0)
        {
            parts.Add("Due reminders to mention if appropriate: " + string.Join("; ", recall.DueIntentions.Select(i => i.Message)));
        }

        if (tools.Count > 0)
        {
            parts.Add("Available tools: " + string.Join(", ", tools.Select(t => t.Name)));
        }

        return string.Join("\n", parts);
    }

    private BrainStateSnapshot PublishState()
    {
        var snap = GetSnapshot();
        _stateChannel.Writer.TryWrite(snap);
        return snap;
    }

    private static string NewSessionId() => $"sess_{DateTimeOffset.UtcNow:yyyyMMdd_HHmmss}_{Guid.NewGuid().ToString("N")[..6]}";

    public ValueTask DisposeAsync()
    {
        _activeTurnCts?.Dispose();
        _stateChannel.Writer.TryComplete();
        return ValueTask.CompletedTask;
    }
}
