using Aiona.Memory.Abstractions;

namespace Aiona.Memory.Stores;

/// <summary>Thread-safe ephemeral ring buffer for Tier 1 sensory telemetry (zero disk persistence).</summary>
public sealed class InMemorySensoryBuffer : ISensoryBuffer
{
    private readonly int _capacity;
    private readonly object _gate = new();
    private readonly LinkedList<SensoryEvent> _items = new();

    public InMemorySensoryBuffer(int capacity = 256)
    {
        _capacity = Math.Max(1, capacity);
    }

    public void Push(SensoryEvent item)
    {
        lock (_gate)
        {
            _items.AddLast(item);
            while (_items.Count > _capacity)
            {
                _items.RemoveFirst();
            }
        }
    }

    public IReadOnlyList<SensoryEvent> GetRecent(TimeSpan window)
    {
        var cutoff = DateTimeOffset.UtcNow - window;
        lock (_gate)
        {
            return _items.Where(e => e.OccurredAtUtc >= cutoff).ToList();
        }
    }

    public void Clear()
    {
        lock (_gate)
        {
            _items.Clear();
        }
    }
}
