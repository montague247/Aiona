using System.Text.Json;
using Aiona.Core.Domain;
using Aiona.Workers.Contracts;
using Aiona.Workers.Json;

namespace Aiona.Workers.Runtime;

/// <summary>Parses JSON-lines messages emitted by the Python wakeword worker in an AOT-safe way.</summary>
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

        SpeakerIdentity? speaker = null;
        if (!string.IsNullOrWhiteSpace(message.SpeakerId))
        {
            var isVerified = message.SpeakerVerified ?? false;
            var displayName = string.IsNullOrWhiteSpace(message.SpeakerName) ? message.SpeakerId : message.SpeakerName;
            speaker = new SpeakerIdentity(
                SpeakerId: message.SpeakerId,
                DisplayName: displayName,
                Confidence: message.SpeakerConfidence ?? 0.0,
                Margin: message.SpeakerMargin ?? 0.0,
                TrustLevel: isVerified ? SpeakerTrustLevel.Verified : SpeakerTrustLevel.Guest,
                IdentifiedAtUtc: detectedAt);
        }

        detection = new WakewordDetectionEvent(
            modelId,
            phrase,
            score,
            nodeId,
            room,
            detectedAt,
            message.AudioArchivePath,
            message.MetadataArchivePath,
            speaker);
        return true;
    }
}
