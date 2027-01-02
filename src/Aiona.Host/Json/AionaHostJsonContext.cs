using System.Text.Json.Serialization;
using Aiona.Core.Config;
using Aiona.Core.Domain;
using Aiona.Memory.Abstractions;
using Aiona.Tools.Abstractions;
using Aiona.Workers.Contracts;

namespace Aiona.Host;

[JsonSourceGenerationOptions(
    PropertyNameCaseInsensitive = true,
    UseStringEnumConverter = true,
    DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull)]
[JsonSerializable(typeof(ModeRequest))]
[JsonSerializable(typeof(ChatRequest))]
[JsonSerializable(typeof(WakewordRequest))]
[JsonSerializable(typeof(WakewordActivationResponse))]
[JsonSerializable(typeof(SpeakerRegisterHttpRequest))]
[JsonSerializable(typeof(SpeakerListHttpRequest))]
[JsonSerializable(typeof(SttTranscriptHttpRequest))]
[JsonSerializable(typeof(SttTranscriptResult))]
[JsonSerializable(typeof(ToolResult))]
[JsonSerializable(typeof(MemoryRecallHttpRequest))]
[JsonSerializable(typeof(HostHealthDto))]
[JsonSerializable(typeof(BrainStateSnapshot))]
[JsonSerializable(typeof(TurnResponse))]
[JsonSerializable(typeof(AiRegistryDocument))]
[JsonSerializable(typeof(MemoryRecallResult))]
[JsonSerializable(typeof(IReadOnlyList<ToolDescriptor>))]
[JsonSerializable(typeof(IReadOnlyList<WorkerHealthStatus>))]
[JsonSerializable(typeof(AudioArchiveStatus))]
[JsonSerializable(typeof(AudioArchiveRecord))]
[JsonSerializable(typeof(IReadOnlyList<AudioArchiveRecord>))]
[JsonSerializable(typeof(AiArchiveStatus))]
[JsonSerializable(typeof(AiArchiveMessageRecord))]
[JsonSerializable(typeof(AiArchiveRecord))]
[JsonSerializable(typeof(IReadOnlyList<AiArchiveRecord>))]
internal sealed partial class AionaHostJsonContext : JsonSerializerContext;
