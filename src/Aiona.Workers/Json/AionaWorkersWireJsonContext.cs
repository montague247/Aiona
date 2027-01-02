using System.Text.Json.Serialization;
using Aiona.Workers.Contracts;

namespace Aiona.Workers.Json;

/// <summary>Compact single-line JSON-Lines source-generation context for stdio worker protocols.</summary>
[JsonSourceGenerationOptions(
    PropertyNameCaseInsensitive = true,
    WriteIndented = false,
    DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull)]
[JsonSerializable(typeof(WakewordWorkerWireMessage))]
[JsonSerializable(typeof(WakewordWorkerCommand))]
[JsonSerializable(typeof(TtsWorkerWireMessage))]
[JsonSerializable(typeof(TtsWorkerCommand))]
public sealed partial class AionaWorkersWireJsonContext : JsonSerializerContext;
