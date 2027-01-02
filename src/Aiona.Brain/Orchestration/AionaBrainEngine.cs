using System.Diagnostics;
using System.Globalization;
using System.Runtime.CompilerServices;
using System.Text.Json;
using System.Text.RegularExpressions;
using System.Threading.Channels;
using Aiona.Brain.Abstractions;
using Aiona.Core.Config;
using Aiona.Core.Domain;
using Aiona.Core.Platform;
using Aiona.Llm.Abstractions;
using Aiona.Llm.Pipeline;
using Aiona.Memory.Abstractions;
using Aiona.Tools.Abstractions;
using Aiona.Workers.Contracts;
using Aiona.Workers.Runtime;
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
    private readonly AiArchiveStore? _aiArchive;
    private readonly ILogger _log = Log.ForContext<AionaBrainEngine>();

    private readonly object _gate = new();
    private readonly Channel<BrainStateSnapshot> _stateChannel = Channel.CreateBounded<BrainStateSnapshot>(
        new BoundedChannelOptions(64) { FullMode = BoundedChannelFullMode.DropOldest });

    private BrainMode _mode;
    private ActivityPhase _phase;
    private string _activeOllamaModel;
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
        ITtsWorker tts,
        AiArchiveStore? aiArchive = null)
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
        _aiArchive = aiArchive;
        _activeOllamaModel = options.PrimaryOllamaModel;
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
                ActiveOllamaModel: _activeOllamaModel,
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

        string? providerId = null;
        string? selectedModel = null;
        string? sysPrompt = null;
        MemoryRecallResult? recall = null;
        IReadOnlyList<AiArchiveMessageRecord>? historyMessages = null;
        IReadOnlyList<string>? availableTools = null;
        var executedTools = new List<string>();
        var fullText = new System.Text.StringBuilder();
        var nativeThinking = new System.Text.StringBuilder();
        long? firstTokenMs = null;

        try
        {
            _working.UpdateScratchpad(turn.SessionId, turn.Speaker.SpeakerId, turn.Language, null);
            _working.AppendTurn(turn.SessionId, new WorkingTurn("user", turn.Speaker.DisplayName, turn.Language, turn.Utterance, turn.ReceivedAtUtc));

            recall = await _retriever.RecallAsync(new MemoryRecallQuery(turn.Utterance, turn.Speaker, turn.Language), ct);
            var route = _router.ResolveRoute("chat", includesPrivateMemory: recall.Episodes.Count > 0 || recall.Facts.Count > 0, allowCloudFallback: _options.AllowCloudFallback);
            providerId = route.Provider.Id;
            selectedModel = await ResolveAvailableModelAsync(route.Model.Id, ct);
            lock (_gate) _activeOllamaModel = selectedModel;

            var session = _working.GetOrCreateSession(turn.SessionId);
            var relevantTools = _tools.SelectRelevant(turn.Utterance, _options.MaxToolsPerTurn);
            availableTools = relevantTools.Select(static t => t.Name).ToList();
            var toolDefs = relevantTools
                .Select(static t => new LlmToolDefinition(t.Name, t.Description, t.ParametersSchemaJson, t.TtsFormattingHint))
                .ToList();
            var registeredSpeakers = await LoadRegisteredSpeakerNamesAsync(turn, ct);
            sysPrompt = BuildSystemPrompt(turn, recall, relevantTools, selectedModel, registeredSpeakers);

            var chatMessages = session.RecentTurns
                .TakeLast(_options.HistoryTurns)
                .Select(t =>
                {
                    var text = t.Role == "user" && !string.IsNullOrWhiteSpace(t.SpeakerName) && !t.SpeakerName.Equals("Guest", StringComparison.OrdinalIgnoreCase)
                        ? $"[Speaker: {t.SpeakerName}] {t.Content}"
                        : t.Content;
                    return new ChatMessageDto(t.Role, text);
                })
                .ToList();
            historyMessages = chatMessages.Select(static m => new AiArchiveMessageRecord(m.Role, m.Content)).ToList();

            lock (_gate)
            {
                _mode = BrainMode.Speaking;
                _phase = ActivityPhase.Speaking;
            }
            PublishState();

            _log.Information(
                "[AI Request] turn={TurnId} model={Model} lang={Language} speaker={Speaker}: {Utterance}",
                turn.TurnId,
                selectedModel,
                turn.Language,
                turn.Speaker.DisplayName,
                turn.Utterance);

            const int maxToolRounds = 4;
            var conversationMessages = new List<ChatMessageDto>(chatMessages);
            var spokenParts = new List<string>();
            string? lastToolSpokenHint = null;

            for (var round = 0; round <= maxToolRounds; round++)
            {
                var roundReq = new LlmCompletionRequest(
                    ModelId: selectedModel,
                    SystemPrompt: sysPrompt,
                    Messages: conversationMessages,
                    StripThinking: true,
                    ToolNames: availableTools,
                    Tools: toolDefs);

                LlmCompletionResponse? roundResponse = null;
                var roundRawText = new System.Text.StringBuilder();

                async IAsyncEnumerable<string> StreamRoundDeltas([EnumeratorCancellation] CancellationToken streamCt)
                {
                    await foreach (var chunk in _chatClient.StreamAsync(roundReq, streamCt))
                    {
                        if (!string.IsNullOrEmpty(chunk.DeltaText))
                        {
                            firstTokenMs ??= sw.ElapsedMilliseconds;
                            roundRawText.Append(chunk.DeltaText);
                            fullText.Append(chunk.DeltaText);
                            yield return chunk.DeltaText;
                        }

                        if (chunk.IsCompleted && chunk.FinalResponse is not null)
                        {
                            roundResponse = chunk.FinalResponse;
                        }
                    }
                }

                await foreach (var sentence in SentenceChunker.ChunkToSentencesAsync(StreamRoundDeltas(ct), ct))
                {
                    var speakableSentence = Aiona.Llm.Clients.OllamaChatClient.SplitThinking(sentence, stripThinking: true).Speakable;
                    if (string.IsNullOrWhiteSpace(speakableSentence)) continue;

                    spokenParts.Add(speakableSentence);
                    _log.Information(
                        "[AI Response] turn={TurnId} model={Model} lang={Language}: {Text}",
                        turn.TurnId,
                        selectedModel,
                        turn.Language,
                        speakableSentence);
                    await SpeakSafelyAsync(turn.TurnId, speakableSentence, turn.Language, ct);
                }

                if (!string.IsNullOrWhiteSpace(roundResponse?.ThinkingText))
                {
                    if (nativeThinking.Length > 0)
                    {
                        nativeThinking.AppendLine();
                    }

                    nativeThinking.Append(roundResponse.ThinkingText.Trim());
                }

                var pendingCalls = roundResponse?.ToolCalls ?? [];
                if (pendingCalls.Count == 0 || round == maxToolRounds)
                {
                    break;
                }

                conversationMessages.Add(new ChatMessageDto(
                    Role: "assistant",
                    Content: roundRawText.ToString(),
                    ToolCalls: pendingCalls));

                var toolCtx = new ToolExecutionContext(turn.TurnId, turn.SessionId, turn.Room, turn.Speaker);
                foreach (var call in pendingCalls)
                {
                    _log.Information(
                        "[AI Tool Call] turn={TurnId} tool={Tool} callId={CallId} args={ArgsJson}",
                        turn.TurnId,
                        call.ToolName,
                        call.CallId,
                        call.ArgumentsJson);

                    var toolResult = await _tools.ExecuteAsync(call.ToolName, call.ArgumentsJson, toolCtx, ct);
                    executedTools.Add(toolResult.ToolName);
                    if (!string.IsNullOrWhiteSpace(toolResult.SpokenHint))
                    {
                        lastToolSpokenHint = toolResult.SpokenHint;
                    }

                    _log.Information(
                        "[AI Tool Result] turn={TurnId} tool={Tool} succeeded={Succeeded} hint=\"{SpokenHint}\"",
                        turn.TurnId,
                        toolResult.ToolName,
                        toolResult.Succeeded,
                        toolResult.SpokenHint);

                    var toolPayload = !string.IsNullOrWhiteSpace(toolResult.SummaryJson)
                        ? toolResult.SummaryJson
                        : toolResult.SpokenHint;
                    conversationMessages.Add(new ChatMessageDto(
                        Role: "tool",
                        Content: toolPayload,
                        ToolCallId: call.CallId,
                        ToolName: toolResult.ToolName));
                }
            }

            var rawOutput = fullText.ToString().Trim();
            var (_, tagThinking) = Aiona.Llm.Clients.OllamaChatClient.SplitThinking(rawOutput, stripThinking: true);
            var thinkingContent = string.IsNullOrWhiteSpace(tagThinking)
                ? nativeThinking.ToString().Trim()
                : string.IsNullOrWhiteSpace(nativeThinking.ToString())
                    ? tagThinking
                    : $"{nativeThinking.ToString().Trim()}\n{tagThinking}";

            var finalContent = spokenParts.Count > 0
                ? string.Join(" ", spokenParts).Trim()
                : Aiona.Llm.Clients.OllamaChatClient.SplitThinking(rawOutput, stripThinking: true).Speakable;

            if (string.IsNullOrWhiteSpace(finalContent) && !string.IsNullOrWhiteSpace(lastToolSpokenHint))
            {
                finalContent = lastToolSpokenHint;
                _log.Information(
                    "[AI Response] turn={TurnId} model={Model} lang={Language} (tool fallback): {Text}",
                    turn.TurnId,
                    selectedModel,
                    turn.Language,
                    finalContent);
                await SpeakSafelyAsync(turn.TurnId, finalContent, turn.Language, ct);
            }

            _working.AppendTurn(turn.SessionId, new WorkingTurn("assistant", "Aiona", turn.Language, finalContent, DateTimeOffset.UtcNow));

            if (string.IsNullOrWhiteSpace(finalContent))
            {
                _log.Warning(
                    "[AI Response] turn={TurnId} model={Model} produced no speakable text (rawChars={RawChars})",
                    turn.TurnId,
                    selectedModel,
                    rawOutput.Length);
            }

            sw.Stop();
            _log.Information(
                "Completed turn {TurnId} in {ElapsedMs}ms (lang={Language}, model={Model}, chars={CharCount})",
                turn.TurnId,
                sw.ElapsedMilliseconds,
                turn.Language,
                selectedModel,
                finalContent.Length);

            await TryArchiveTurnAsync(
                turn: turn,
                source: turn.IsVoiceTurn ? "voice_turn" : "text_prompt",
                providerId: providerId,
                modelId: selectedModel,
                systemPrompt: sysPrompt,
                historyMessages: historyMessages,
                recall: recall,
                availableTools: availableTools,
                executedTools: executedTools,
                assistantOutput: finalContent,
                rawOutput: rawOutput,
                thinkingOutput: string.IsNullOrWhiteSpace(thinkingContent) ? null : thinkingContent,
                ttsVoice: _options.TtsVoice,
                firstTokenMs: firstTokenMs,
                elapsedMs: sw.ElapsedMilliseconds,
                cancelled: false,
                errorMessage: null);

            return new TurnResponse(turn.TurnId, finalContent, turn.Language, selectedModel, executedTools, sw.ElapsedMilliseconds);
        }
        catch (OperationCanceledException)
        {
            sw.Stop();
            _log.Information("Turn {TurnId} cancelled (barge-in or caller abort)", turn.TurnId);
            var rawPartial = fullText.ToString().Trim();
            var (speakablePartial, thinkingPartial) = Aiona.Llm.Clients.OllamaChatClient.SplitThinking(rawPartial, stripThinking: true);
            await TryArchiveTurnAsync(
                turn: turn,
                source: turn.IsVoiceTurn ? "voice_turn" : "text_prompt",
                providerId: providerId,
                modelId: selectedModel ?? _activeOllamaModel,
                systemPrompt: sysPrompt,
                historyMessages: historyMessages,
                recall: recall,
                availableTools: availableTools,
                executedTools: executedTools,
                assistantOutput: speakablePartial,
                rawOutput: rawPartial,
                thinkingOutput: string.IsNullOrWhiteSpace(thinkingPartial) ? null : thinkingPartial,
                ttsVoice: _options.TtsVoice,
                firstTokenMs: firstTokenMs,
                elapsedMs: sw.ElapsedMilliseconds,
                cancelled: true,
                errorMessage: "Cancelled");
            return new TurnResponse(turn.TurnId, string.Empty, turn.Language, _activeOllamaModel, [], sw.ElapsedMilliseconds, Cancelled: true);
        }
        catch (HttpRequestException ex) when (!ct.IsCancellationRequested)
        {
            sw.Stop();
            _log.Warning(ex, "Ollama request failed during turn {TurnId}; speaking offline notice", turn.TurnId);
            var fallbackReply = string.Equals(turn.Language, "de", StringComparison.OrdinalIgnoreCase)
                ? "Ollama ist momentan nicht erreichbar. Bitte prüfe, ob ein lokales Sprachmodell läuft."
                : "Ollama is currently unavailable. Please make sure a local chat model is running.";
            await SpeakSafelyAsync(turn.TurnId, fallbackReply, turn.Language, ct);
            await TryArchiveTurnAsync(
                turn: turn,
                source: "error_fallback",
                providerId: providerId,
                modelId: selectedModel ?? _activeOllamaModel,
                systemPrompt: sysPrompt,
                historyMessages: historyMessages,
                recall: recall,
                availableTools: availableTools,
                executedTools: executedTools,
                assistantOutput: fallbackReply,
                rawOutput: null,
                thinkingOutput: null,
                ttsVoice: _options.TtsVoice,
                firstTokenMs: firstTokenMs,
                elapsedMs: sw.ElapsedMilliseconds,
                cancelled: false,
                errorMessage: ex.Message);
            return new TurnResponse(turn.TurnId, fallbackReply, turn.Language, _activeOllamaModel, [], sw.ElapsedMilliseconds);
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

    private async Task<string> ResolveAvailableModelAsync(string routedModelId, CancellationToken cancellationToken)
    {
        var installed = await _chatClient.ListAvailableModelsAsync(cancellationToken).ConfigureAwait(false);
        if (installed.Count == 0)
        {
            return routedModelId;
        }

        var preferredCandidates = new[]
        {
            _options.PrimaryOllamaModel,
            routedModelId,
        };

        foreach (var candidate in preferredCandidates)
        {
            if (string.IsNullOrWhiteSpace(candidate))
            {
                continue;
            }

            var matched = MatchInstalledModel(installed, candidate.Trim());
            if (matched is not null)
            {
                return matched;
            }
        }

        var firstChatModel = installed.FirstOrDefault(static m => !IsLikelyEmbeddingModel(m)) ?? installed[0];
        _log.Information(
            "Configured Ollama model '{Configured}' is not installed locally; falling back to available model '{Available}'.",
            routedModelId,
            firstChatModel);
        return firstChatModel;
    }

    private static string? MatchInstalledModel(IReadOnlyList<string> installed, string candidate)
    {
        var exact = installed.FirstOrDefault(m => string.Equals(m, candidate, StringComparison.OrdinalIgnoreCase));
        if (exact is not null)
        {
            return exact;
        }

        var candidateBase = candidate.Split(':', 2)[0];
        return installed.FirstOrDefault(m =>
            string.Equals(m.Split(':', 2)[0], candidateBase, StringComparison.OrdinalIgnoreCase));
    }

    private static bool IsLikelyEmbeddingModel(string modelName)
    {
        var lower = modelName.ToLowerInvariant();
        return lower.Contains("embed", StringComparison.Ordinal)
               || lower.StartsWith("bge-", StringComparison.Ordinal)
               || lower.Contains("minilm", StringComparison.Ordinal);
    }

    private async Task<IReadOnlyList<string>> LoadRegisteredSpeakerNamesAsync(
        TurnContext turn,
        CancellationToken cancellationToken)
    {
        var hasListTool = _tools.ListAll().Any(static t =>
            string.Equals(t.Name, "aiona.speaker.list", StringComparison.OrdinalIgnoreCase));
        if (!hasListTool)
        {
            return [];
        }

        try
        {
            var toolCtx = new ToolExecutionContext(turn.TurnId, turn.SessionId, turn.Room, turn.Speaker);
            var res = await _tools.ExecuteAsync("aiona.speaker.list", "{}", toolCtx, cancellationToken).ConfigureAwait(false);
            if (!res.Succeeded || string.IsNullOrWhiteSpace(res.SummaryJson))
            {
                return [];
            }

            using var doc = JsonDocument.Parse(res.SummaryJson);
            if (!doc.RootElement.TryGetProperty("speakers", out var arr) || arr.ValueKind != JsonValueKind.Array)
            {
                return [];
            }

            var names = new List<string>();
            foreach (var item in arr.EnumerateArray())
            {
                if (item.ValueKind == JsonValueKind.Object
                    && item.TryGetProperty("name", out var nameEl)
                    && nameEl.ValueKind == JsonValueKind.String)
                {
                    var name = nameEl.GetString()?.Trim();
                    if (!string.IsNullOrWhiteSpace(name))
                    {
                        names.Add(name);
                    }
                }
            }

            return names;
        }
        catch (Exception ex) when (ex is not OperationCanceledException)
        {
            _log.Debug(ex, "Unable to read registered speakers for turn context");
            return [];
        }
    }

    private async Task SpeakSafelyAsync(
        string turnId,
        string text,
        string language,
        CancellationToken cancellationToken)
    {
        try
        {
            await _tts.SpeakAsync(
                new TtsSpeakRequest(turnId, text, _options.TtsVoice, language),
                telemetry =>
                {
                    lock (_gate) _corona = telemetry;
                    PublishState();
                },
                cancellationToken).ConfigureAwait(false);
        }
        catch (OperationCanceledException)
        {
            throw;
        }
        catch (Exception ex)
        {
            _log.Warning(ex, "TTS playback failed for turn {TurnId}", turnId);
        }
    }

    private async Task TryArchiveTurnAsync(
        TurnContext turn,
        string source,
        string? providerId,
        string modelId,
        string? systemPrompt,
        IReadOnlyList<AiArchiveMessageRecord>? historyMessages,
        MemoryRecallResult? recall,
        IReadOnlyList<string>? availableTools,
        IReadOnlyList<string> executedTools,
        string? assistantOutput,
        string? rawOutput,
        string? thinkingOutput,
        string? ttsVoice,
        long? firstTokenMs,
        long elapsedMs,
        bool cancelled,
        string? errorMessage)
    {
        if (_aiArchive is null || !_aiArchive.IsActive)
        {
            return;
        }

        try
        {
            await _aiArchive.RecordTurnAsync(
                new AiArchiveRecord(
                    EventId: string.Empty,
                    Kind: "llm_turn",
                    TurnId: turn.TurnId,
                    CapturedAtUtc: DateTimeOffset.UtcNow,
                    Environment: _aiArchive.EnvironmentName,
                    Source: source,
                    SessionId: turn.SessionId,
                    NodeId: turn.NodeId,
                    Room: turn.Room,
                    IsVoiceTurn: turn.IsVoiceTurn,
                    SpeakerId: turn.Speaker.SpeakerId,
                    SpeakerName: turn.Speaker.DisplayName,
                    SpeakerTrust: turn.Speaker.TrustLevel.ToString(),
                    SpeakerConfidence: Math.Round(turn.Speaker.Confidence, 4),
                    Language: turn.Language,
                    LogicalRole: "chat",
                    ProviderId: providerId,
                    ModelId: modelId,
                    UserInput: turn.Utterance,
                    SystemPrompt: systemPrompt,
                    HistoryMessages: historyMessages,
                    RecalledFactsCount: recall?.Facts.Count,
                    RecalledEpisodesCount: recall?.Episodes.Count,
                    RecalledSkillsCount: recall?.Skills.Count,
                    DueIntentionsCount: recall?.DueIntentions.Count,
                    AvailableTools: availableTools,
                    ExecutedTools: executedTools,
                    AssistantOutput: assistantOutput,
                    RawOutput: rawOutput,
                    ThinkingOutput: thinkingOutput,
                    TtsVoice: ttsVoice,
                    FirstTokenMs: firstTokenMs,
                    ElapsedMs: elapsedMs,
                    Cancelled: cancelled,
                    ErrorMessage: errorMessage),
                CancellationToken.None).ConfigureAwait(false);
        }
        catch (Exception ex)
        {
            _log.Debug(ex, "Skipped AI archive write for turn {TurnId}", turn.TurnId);
        }
    }

    private string BuildSystemPrompt(
        TurnContext turn,
        MemoryRecallResult recall,
        IReadOnlyList<ToolDescriptor> tools,
        string selectedModel,
        IReadOnlyList<string> registeredSpeakers)
    {
        var langName = turn.Language.ToLowerInvariant() switch
        {
            "de" => "German",
            "fr" => "French",
            "es" => "Spanish",
            _ => "English",
        };

        var now = DateTimeOffset.Now;
        var platform = PlatformEnvironmentInfo.Detect();
        var speakerDesc = turn.Speaker.TrustLevel == SpeakerTrustLevel.Guest || turn.Speaker.SpeakerId == "guest"
            ? "Anonymous / unregistered speaker (Guest)"
            : $"{turn.Speaker.DisplayName} (id={turn.Speaker.SpeakerId}, trust={turn.Speaker.TrustLevel}, confidence={turn.Speaker.Confidence:F2})";

        var parts = new List<string>
        {
            "Your name is Aiona — the omnipresent intelligence that permeates and connects everything.",
        };

        if (!string.IsNullOrWhiteSpace(_options.SystemPrompt))
        {
            parts.Add(_options.SystemPrompt.Trim());
        }

        parts.Add(string.Empty);
        parts.Add(
            $"LANGUAGE REQUIREMENT: The user's input language is {langName} ({turn.Language}). You MUST reply strictly and exclusively in {langName} in concise, natural spoken sentences suitable for text-to-speech.");

        parts.Add(string.Empty);
        parts.Add("Runtime context (use only when relevant; do not invent facts beyond this):");
        parts.Add($"- Local date & time: {now.ToString("dddd, yyyy-MM-dd HH:mm zzz", CultureInfo.InvariantCulture)}");
        parts.Add($"- Channel & location: {(turn.IsVoiceTurn ? "voice microphone" : "text input")} (node={turn.NodeId}, room={turn.Room})");
        parts.Add($"- Active speaker: {speakerDesc}");
        parts.Add($"- Registered speakers: {(registeredSpeakers.Count > 0 ? string.Join(", ", registeredSpeakers) : "none yet")}");
        parts.Add($"- Active pipeline: wakeword={_options.WakewordModel}, stt={_options.SttModel}, llm={selectedModel}, tts={_options.TtsVoice}");
        parts.Add($"- Host environment: {platform.Platform} ({platform.Architecture}, OS={platform.OsDescription})");

        if (recall.Facts.Count > 0)
        {
            parts.Add("Known facts: " + string.Join("; ", recall.Facts.Select(f => $"{f.Subject} {f.Predicate} {f.ObjectValue}")));
        }

        if (recall.Episodes.Count > 0)
        {
            parts.Add("Recent relevant episodes: " + string.Join(" | ", recall.Episodes.Select(e => e.Summary)));
        }

        if (recall.Skills.Count > 0)
        {
            parts.Add("Known procedural skills: " + string.Join("; ", recall.Skills.Select(s => $"{s.TriggerPhrase}: {s.Description}")));
        }

        if (recall.DueIntentions.Count > 0)
        {
            parts.Add("Due reminders to mention if appropriate: " + string.Join("; ", recall.DueIntentions.Select(i => i.Message)));
        }

        if (tools.Count > 0)
        {
            parts.Add("- Tool usage: Call available tools directly when an action or live lookup is needed (e.g., `aiona.speaker.register` to enroll a new speaker or ask for their name, `aiona.speaker.list` to check registered speakers, reminders, memory, diagnostics), passing the user's language code, and summarize the tool result naturally for speech.");
            parts.Add("- Available tools: " + string.Join("; ", tools.Select(t => $"{t.Name} ({t.Description})")));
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
