namespace Aiona.Workers.Contracts;

public sealed record WorkerDescriptor(
    string Name,
    string PythonModule,
    string Endpoint);
