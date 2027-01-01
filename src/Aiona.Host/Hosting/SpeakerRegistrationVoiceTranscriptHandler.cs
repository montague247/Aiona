using System.Text.Json;
using Aiona.Brain.Abstractions;
using Aiona.Core.Domain;
using Aiona.Tools.Abstractions;
using Aiona.Tools.Builtins;
using Aiona.Workers.Contracts;
using Serilog;

namespace Aiona.Host;

/// <summary>Extends LoggingVoiceTranscriptHandler with rule-based text matching that invokes aiona.speaker.register just as a future AI tool caller will.</summary>
internal sealed class SpeakerRegistrationVoiceTranscriptHandler : LoggingVoiceTranscriptHandler
{
    private static readonly TimeSpan PendingTimeout = TimeSpan.FromMinutes(2);

    private readonly IToolRegistry _tools;
    private readonly Serilog.ILogger _log = Log.ForContext<SpeakerRegistrationVoiceTranscriptHandler>();
    private readonly object _stateGate = new();

    private string? _pendingSpeakerId;
    private string? _pendingLanguage;
    private DateTimeOffset? _pendingCreatedUtc;

    public SpeakerRegistrationVoiceTranscriptHandler(
        IAionaBrain brain,
        IToolRegistry tools)
        : base(brain)
    {
        _tools = tools;
    }

    public override async Task<TurnResponse?> HandleTranscriptAsync(
        SttTranscriptEvent transcript,
        CancellationToken cancellationToken = default)
    {
        await base.HandleTranscriptAsync(transcript, cancellationToken);

        var (argsRequest, hasPending) = ResolveRegistrationArguments(transcript);
        if (argsRequest is null)
        {
            return null;
        }

        var argsJson = JsonSerializer.Serialize(argsRequest, AionaHostJsonContext.Default.SpeakerRegisterHttpRequest);
        var snapshot = Brain.GetSnapshot();
        var ctx = new ToolExecutionContext(
            TurnId: $"stt_{Guid.NewGuid().ToString("N")[..8]}",
            SessionId: hasPending ? "voice_register_followup" : "voice_register",
            Room: transcript.Room,
            Speaker: transcript.Speaker ?? snapshot.CurrentSpeaker);

        _log.Information("[AI Tool Dispatch] Executing aiona.speaker.register args={ArgsJson}", argsJson);
        var result = await _tools.ExecuteAsync("aiona.speaker.register", argsJson, ctx, cancellationToken);
        UpdatePendingState(result);

        _log.Information(
            "[AI Tool Result] tool={Tool} succeeded={Succeeded} hint=\"{SpokenHint}\"",
            result.ToolName,
            result.Succeeded,
            result.SpokenHint);

        return null;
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
