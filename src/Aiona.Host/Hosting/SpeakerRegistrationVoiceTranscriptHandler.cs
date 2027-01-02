using System.Diagnostics;
using System.Text.Json;
using Aiona.Brain.Abstractions;
using Aiona.Core.Config;
using Aiona.Core.Domain;
using Aiona.Tools.Abstractions;
using Aiona.Tools.Builtins;
using Aiona.Workers.Contracts;
using Aiona.Workers.Runtime;
using Serilog;

namespace Aiona.Host;

/// <summary>
/// Extends <see cref="LoggingVoiceTranscriptHandler"/> with rule-based EN/DE speaker registration
/// and listing tool dispatch, forwarding general STT transcripts to <see cref="IAionaBrain"/> (Ollama -> TTS).
/// </summary>
public sealed class SpeakerRegistrationVoiceTranscriptHandler : LoggingVoiceTranscriptHandler
{
    private static readonly TimeSpan PendingTimeout = TimeSpan.FromMinutes(2);

    private readonly IToolRegistry _tools;
    private readonly ITtsWorker? _tts;
    private readonly IContinuousVoiceWorker? _voiceWorker;
    private readonly AiArchiveStore? _aiArchive;
    private readonly BrainOptions _options;
    private readonly Serilog.ILogger _log = Log.ForContext<SpeakerRegistrationVoiceTranscriptHandler>();
    private readonly object _stateGate = new();

    private string? _pendingSpeakerId;
    private string? _pendingLanguage;
    private DateTimeOffset? _pendingCreatedUtc;

    public SpeakerRegistrationVoiceTranscriptHandler(
        IAionaBrain brain,
        IToolRegistry tools,
        ITtsWorker? tts = null,
        BrainOptions? options = null,
        IContinuousVoiceWorker? voiceWorker = null,
        AiArchiveStore? aiArchive = null)
        : base(brain)
    {
        _tools = tools;
        _tts = tts;
        _options = options ?? new BrainOptions();
        _voiceWorker = voiceWorker;
        _aiArchive = aiArchive;
    }

    public override async Task<TurnResponse?> HandleTranscriptAsync(
        SttTranscriptEvent transcript,
        CancellationToken cancellationToken = default)
    {
        await base.HandleTranscriptAsync(transcript, cancellationToken);

        var snapshot = Brain.GetSnapshot();
        var activeSpeaker = transcript.Speaker ?? snapshot.CurrentSpeaker;
        var resolvedLang = string.IsNullOrWhiteSpace(transcript.DetectedLanguage)
            ? "en"
            : transcript.DetectedLanguage.Trim().ToLowerInvariant();

        var listIntent = SpeakerRegistrationIntentParser.TryMatchListIntent(
            transcript.Text,
            transcript.DetectedLanguage);
        if (listIntent is not null)
        {
            var listArgsJson = JsonSerializer.Serialize(
                new SpeakerListHttpRequest(listIntent.Language),
                AionaHostJsonContext.Default.SpeakerListHttpRequest);
            var listCtx = new ToolExecutionContext(
                TurnId: $"stt_{Guid.NewGuid().ToString("N")[..8]}",
                SessionId: "voice_speaker_list",
                Room: transcript.Room,
                Speaker: activeSpeaker);

            var sw = Stopwatch.StartNew();
            _log.Information("[AI Tool Dispatch] Executing aiona.speaker.list args={ArgsJson}", listArgsJson);
            var listResult = await _tools.ExecuteAsync("aiona.speaker.list", listArgsJson, listCtx, cancellationToken);
            sw.Stop();
            _log.Information(
                "[AI Tool Result] tool={Tool} succeeded={Succeeded} hint=\"{SpokenHint}\"",
                listResult.ToolName,
                listResult.Succeeded,
                listResult.SpokenHint);
            await ArchiveToolTurnAsync(listCtx, transcript, listResult, listIntent.Language, sw.ElapsedMilliseconds);
            await SpeakToolHintAsync(listCtx.TurnId, listResult.SpokenHint, listIntent.Language, cancellationToken);
            return new TurnResponse(listCtx.TurnId, listResult.SpokenHint, listIntent.Language, snapshot.ActiveOllamaModel, [listResult.ToolName], sw.ElapsedMilliseconds);
        }

        var (argsRequest, hasPending) = ResolveRegistrationArguments(transcript);
        if (argsRequest is not null)
        {
            var argsJson = JsonSerializer.Serialize(argsRequest, AionaHostJsonContext.Default.SpeakerRegisterHttpRequest);
            var ctx = new ToolExecutionContext(
                TurnId: $"stt_{Guid.NewGuid().ToString("N")[..8]}",
                SessionId: hasPending ? "voice_register_followup" : "voice_register",
                Room: transcript.Room,
                Speaker: activeSpeaker);

            var sw = Stopwatch.StartNew();
            _log.Information("[AI Tool Dispatch] Executing aiona.speaker.register args={ArgsJson}", argsJson);
            var result = await _tools.ExecuteAsync("aiona.speaker.register", argsJson, ctx, cancellationToken);
            sw.Stop();
            UpdatePendingState(result);

            _log.Information(
                "[AI Tool Result] tool={Tool} succeeded={Succeeded} hint=\"{SpokenHint}\"",
                result.ToolName,
                result.Succeeded,
                result.SpokenHint);
            var replyLang = argsRequest.Language ?? resolvedLang;
            await ArchiveToolTurnAsync(ctx, transcript, result, replyLang, sw.ElapsedMilliseconds);
            await SpeakToolHintAsync(ctx.TurnId, result.SpokenHint, replyLang, cancellationToken);
            return new TurnResponse(ctx.TurnId, result.SpokenHint, replyLang, snapshot.ActiveOllamaModel, [result.ToolName], sw.ElapsedMilliseconds);
        }

        _log.Information(
            "Dispatching STT transcript from {Speaker} ({Lang}) to AionaBrain (Ollama -> TTS)",
            activeSpeaker.DisplayName,
            resolvedLang);

        return await Brain.SubmitVoiceTranscriptAsync(
            transcript: transcript.Text,
            detectedLanguage: resolvedLang,
            speaker: activeSpeaker,
            nodeId: transcript.NodeId,
            room: transcript.Room,
            cancellationToken: cancellationToken);
    }

    private async Task ArchiveToolTurnAsync(
        ToolExecutionContext ctx,
        SttTranscriptEvent transcript,
        ToolResult result,
        string language,
        long elapsedMs)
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
                    Kind: "tool_turn",
                    TurnId: ctx.TurnId,
                    CapturedAtUtc: DateTimeOffset.UtcNow,
                    Environment: _aiArchive.EnvironmentName,
                    Source: "tool_dispatch",
                    SessionId: ctx.SessionId,
                    NodeId: transcript.NodeId,
                    Room: ctx.Room,
                    IsVoiceTurn: true,
                    SpeakerId: ctx.Speaker.SpeakerId,
                    SpeakerName: ctx.Speaker.DisplayName,
                    SpeakerTrust: ctx.Speaker.TrustLevel.ToString(),
                    SpeakerConfidence: Math.Round(ctx.Speaker.Confidence, 4),
                    Language: language,
                    UserInput: transcript.Text,
                    ExecutedTools: [result.ToolName],
                    AssistantOutput: result.SpokenHint,
                    RawOutput: result.SummaryJson,
                    TtsVoice: _options.TtsVoice,
                    ElapsedMs: elapsedMs,
                    ErrorMessage: result.Succeeded ? null : result.SpokenHint),
                CancellationToken.None);
        }
        catch (Exception ex)
        {
            _log.Debug(ex, "Skipped AI archive write for tool turn {TurnId}", ctx.TurnId);
        }
    }

    private async Task SpeakToolHintAsync(
        string turnId,
        string? spokenHint,
        string language,
        CancellationToken cancellationToken)
    {
        if (_tts is null || string.IsNullOrWhiteSpace(spokenHint))
        {
            return;
        }

        try
        {
            if (_voiceWorker is not null)
            {
                await _voiceWorker.SetTtsActiveAsync(true, cancellationToken);
            }

            _log.Information(
                "[AI Response] turn={TurnId} tool=true lang={Language}: {Text}",
                turnId,
                language,
                spokenHint);
            await _tts.SpeakAsync(
                new TtsSpeakRequest(turnId, spokenHint, _options.TtsVoice, language),
                cancellationToken: cancellationToken);
        }
        catch (OperationCanceledException)
        {
            throw;
        }
        catch (Exception ex)
        {
            _log.Warning(ex, "Failed to speak tool response via TTS");
        }
        finally
        {
            if (_voiceWorker is not null)
            {
                try
                {
                    await _voiceWorker.SetTtsActiveAsync(false, CancellationToken.None);
                }
                catch
                {
                }
            }
        }
    }

    private (SpeakerRegisterHttpRequest? Request, bool WasPending) ResolveRegistrationArguments(SttTranscriptEvent transcript)
    {
        var intent = SpeakerRegistrationIntentParser.TryMatchStartIntent(transcript.Text, transcript.DetectedLanguage);
        if (intent is not null)
        {
            return (
                new SpeakerRegisterHttpRequest(
                    Name: intent.SpeakerName,
                    Language: intent.Language),
                false);
        }

        string? pendingId;
        string? pendingLang;
        lock (_stateGate)
        {
            if (_pendingSpeakerId is null
                || _pendingCreatedUtc is null
                || DateTimeOffset.UtcNow - _pendingCreatedUtc.Value > PendingTimeout)
            {
                _pendingSpeakerId = null;
                _pendingLanguage = null;
                _pendingCreatedUtc = null;
                return (null, false);
            }

            pendingId = _pendingSpeakerId;
            pendingLang = _pendingLanguage;
        }

        if (!SpeakerRegistrationIntentParser.TryExtractFollowUpName(transcript.Text, out var name, out var isCancel))
        {
            return (null, false);
        }

        if (isCancel)
        {
            ClearPendingState();
            _log.Information("Cancelled pending speaker registration ({SpeakerId}) by voice.", pendingId);
            return (null, false);
        }

        return (
            new SpeakerRegisterHttpRequest(
                Name: name,
                SpeakerId: pendingId,
                Language: pendingLang ?? transcript.DetectedLanguage),
            true);
    }

    private void UpdatePendingState(ToolResult result)
    {
        if (!result.Succeeded || string.IsNullOrWhiteSpace(result.SummaryJson))
        {
            return;
        }

        try
        {
            using var doc = JsonDocument.Parse(result.SummaryJson);
            var root = doc.RootElement;
            var status = root.TryGetProperty("status", out var statusEl) ? statusEl.GetString() : null;
            var speakerId = root.TryGetProperty("speaker_id", out var idEl) ? idEl.GetString() : null;
            var language = root.TryGetProperty("language", out var langEl) ? langEl.GetString() : null;

            lock (_stateGate)
            {
                if (string.Equals(status, "awaiting_name", StringComparison.OrdinalIgnoreCase)
                    && !string.IsNullOrWhiteSpace(speakerId))
                {
                    _pendingSpeakerId = speakerId;
                    _pendingLanguage = language;
                    _pendingCreatedUtc = DateTimeOffset.UtcNow;
                }
                else
                {
                    _pendingSpeakerId = null;
                    _pendingLanguage = null;
                    _pendingCreatedUtc = null;
                }
            }
        }
        catch (JsonException)
        {
        }
    }

    private void ClearPendingState()
    {
        lock (_stateGate)
        {
            _pendingSpeakerId = null;
            _pendingLanguage = null;
            _pendingCreatedUtc = null;
        }
    }
}
