using System.Text.Json.Serialization;
using Aiona.Workers.Contracts;

namespace Aiona.Workers.Json;

/// <summary>AOT source-generated JSON serialization context for worker IPC messages.</summary>
[JsonSourceGenerationOptions(
    PropertyNameCaseInsensitive = true,
    DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull)]
[JsonSerializable(typeof(WakewordWorkerWireMessage))]
[JsonSerializable(typeof(WakewordWorkerCommand))]
public sealed partial class AionaWorkersJsonContext : JsonSerializerContext;
