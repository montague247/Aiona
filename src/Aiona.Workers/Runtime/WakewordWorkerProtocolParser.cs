using System.Text.Json;
using Aiona.Core.Domain;
using Aiona.Workers.Contracts;
using Aiona.Workers.Json;

namespace Aiona.Workers.Runtime;

/// <summary>Parses JSON-lines messages emitted by the Python wakeword/STT voice worker in an AOT-safe way.</summary>
public static class WakewordWorkerProtocolParser
{
    public static WakewordWorkerWireMessage? TryParseLine(string? line)
    {
        if (string.IsNullOrWhiteSpace(line))
        {
            return null;
        }

        var trimmed = line.Trim();
        if (!trimmed.StartsWith('{'))
        {
            return null;
        }

        try
        {
            return JsonSerializer.Deserialize(trimmed, AionaWorkersJsonContext.Default.WakewordWorkerWireMessage);
        }
        catch (JsonException)
        {
            return null;
        }
    }

    public static bool TryToDetectionEvent(
        WakewordWorkerWireMessage? message,
        string fallbackModelId,
        string fallbackNodeId,
        string fallbackRoom,
        out WakewordDetectionEvent? detection)
    {
        if (message is null || !string.Equals(message.Type, "wakeword_detected", StringComparison.OrdinalIgnoreCase))
        {
            detection = null;
            return false;
        }

        var modelId = string.IsNullOrWhiteSpace(message.ModelId) ? fallbackModelId : message.ModelId;
        var phrase = string.IsNullOrWhiteSpace(message.Phrase) ? modelId : message.Phrase;
        var score = message.Score ?? 1.0;
        var nodeId = string.IsNullOrWhiteSpace(message.NodeId) ? fallbackNodeId : message.NodeId;
        var room = string.IsNullOrWhiteSpace(message.Room) ? fallbackRoom : message.Room;
        var detectedAt = message.DetectedAtUtc ?? DateTimeOffset.UtcNow;

        detection = new WakewordDetectionEvent(
            modelId,
            phrase,
            score,
            nodeId,
            room,
            detectedAt,
            message.AudioArchivePath,
            message.MetadataArchivePath,
            BuildSpeakerIdentity(message, detectedAt));
        return true;
    }

    public static bool TryToVoiceEvent(
        WakewordWorkerWireMessage? message,
        string fallbackModelId,
        string fallbackNodeId,
        string fallbackRoom,
        out VoiceListenerEvent? voiceEvent)
    {
        if (message is null)
        {
            voiceEvent = null;
            return false;
        }

        if (TryToDetectionEvent(message, fallbackModelId, fallbackNodeId, fallbackRoom, out var detection)
            && detection is not null)
        {
            voiceEvent = new VoiceListenerEvent(VoiceListenerEventKind.WakewordDetected, detection.DetectedAtUtc, Wakeword: detection);
            return true;
        }

        var timestamp = message.DetectedAtUtc ?? DateTimeOffset.UtcNow;
        var nodeId = string.IsNullOrWhiteSpace(message.NodeId) ? fallbackNodeId : message.NodeId;
        var room = string.IsNullOrWhiteSpace(message.Room) ? fallbackRoom : message.Room;

        if (string.Equals(message.Type, "stt_transcript", StringComparison.OrdinalIgnoreCase)
            && !string.IsNullOrWhiteSpace(message.Text))
        {
            var transcript = new SttTranscriptEvent(
                Text: message.Text.Trim(),
                DetectedLanguage: string.IsNullOrWhiteSpace(message.DetectedLanguage) ? "en" : message.DetectedLanguage.Trim().ToLowerInvariant(),
                DurationMs: message.DurationMs ?? 0,
                InferenceMs: message.InferenceMs ?? 0,
                NodeId: nodeId,
                Room: room,
                CapturedAtUtc: timestamp,
                Speaker: BuildSpeakerIdentity(message, timestamp),
                AudioArchivePath: message.AudioArchivePath,
                MetadataArchivePath: message.MetadataArchivePath);
            voiceEvent = new VoiceListenerEvent(VoiceListenerEventKind.TranscriptReceived, timestamp, Transcript: transcript);
            return true;
        }

        if (string.Equals(message.Type, "speech_activity", StringComparison.OrdinalIgnoreCase))
        {
            voiceEvent = new VoiceListenerEvent(VoiceListenerEventKind.SpeechActivity, timestamp);
            return true;
        }

        if (string.Equals(message.Type, "mode_changed", StringComparison.OrdinalIgnoreCase))
        {
            voiceEvent = new VoiceListenerEvent(
                VoiceListenerEventKind.ModeChanged,
                timestamp,
                Mode: message.Mode,
                Reason: message.Reason);
            return true;
        }

        voiceEvent = null;
        return false;
    }

    private static SpeakerIdentity? BuildSpeakerIdentity(WakewordWorkerWireMessage message, DateTimeOffset timestamp)
    {
        if (string.IsNullOrWhiteSpace(message.SpeakerId))
        {
            return null;
        }

        var isVerified = message.SpeakerVerified ?? false;
        var displayName = string.IsNullOrWhiteSpace(message.SpeakerName) ? message.SpeakerId : message.SpeakerName;
        return new SpeakerIdentity(
            SpeakerId: message.SpeakerId,
            DisplayName: displayName,
            Confidence: message.SpeakerConfidence ?? 0.0,
            Margin: message.SpeakerMargin ?? 0.0,
            TrustLevel: isVerified ? SpeakerTrustLevel.Verified : SpeakerTrustLevel.Guest,
            IdentifiedAtUtc: timestamp);
    }
}
