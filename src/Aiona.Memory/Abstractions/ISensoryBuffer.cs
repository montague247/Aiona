namespace Aiona.Memory.Abstractions;

public interface ISensoryBuffer
{
    void Push(SensoryEvent item);
    IReadOnlyList<SensoryEvent> GetRecent(TimeSpan window);
    void Clear();
}
