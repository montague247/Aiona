using Aiona.Core.Domain;

namespace Aiona.Memory.Abstractions;

public interface ISemanticMemoryStore
{
    /// <summary>Asserts a triple; supersedes any conflicting active triple with same (Subject, Predicate, Owner, Visibility).</summary>
    Task AssertFactAsync(SemanticTriple triple, CancellationToken cancellationToken = default);
    Task<IReadOnlyList<SemanticTriple>> QueryFactsAsync(
        string queryText,
        SpeakerIdentity speaker,
        int limit = 8,
        CancellationToken cancellationToken = default);
}
