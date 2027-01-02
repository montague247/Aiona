using System.Text.Json.Serialization;
using Aiona.Core.Config;
using Aiona.Core.Domain;
using Aiona.Core.Platform;

namespace Aiona.Core.Json;

/// <summary>AOT source-generated JSON serialization context for all Aiona.Core types.</summary>
[JsonSourceGenerationOptions(
    PropertyNameCaseInsensitive = true,
    WriteIndented = true,
    UseStringEnumConverter = true,
    DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull)]
[JsonSerializable(typeof(AiRegistryDocument))]
[JsonSerializable(typeof(AiArchiveOptions))]
[JsonSerializable(typeof(AudioArchiveOptions))]
[JsonSerializable(typeof(BrainOptions))]
[JsonSerializable(typeof(BrainStateSnapshot))]
[JsonSerializable(typeof(TurnContext))]
[JsonSerializable(typeof(TurnResponse))]
[JsonSerializable(typeof(SpeakerIdentity))]
[JsonSerializable(typeof(CoronaTelemetry))]
[JsonSerializable(typeof(PlatformEnvironmentInfo))]
public sealed partial class AionaCoreJsonContext : JsonSerializerContext;
