namespace Aiona.Workers.Contracts;

public enum WorkerState
{
    Stopped,
    Starting,
    Healthy,
    Degraded,
    Faulted
}
