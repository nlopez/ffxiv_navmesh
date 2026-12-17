using System;
using System.Buffers;
using System.Collections.Concurrent;
using System.Threading;

namespace Navmesh;

/// <summary>
/// Scoped per-build array pools so large tile-build LOH buffers are dropped when a navmesh build ends
/// instead of remaining pinned indefinitely inside <see cref="ArrayPool{T}.Shared"/>.
/// </summary>
internal sealed class BuildArrayPools
{
    private const int DefaultMaxArrayLength = 16 * 1024 * 1024;
    private static readonly AsyncLocal<BuildArrayPools?> _current = new();

    private readonly ConcurrentDictionary<Type, object> _pools = new();
    private readonly int _maxArraysPerBucket;

    private BuildArrayPools(int threadCount)
    {
        _maxArraysPerBucket = Math.Clamp(threadCount * 2, 2, 8);
    }

    public static IDisposable BeginScope(int threadCount)
    {
        var previous = _current.Value;
        _current.Value = new BuildArrayPools(threadCount);
        return new Scope(previous);
    }

    public static ArrayPool<T> Get<T>()
        => _current.Value?.GetPool<T>() ?? ArrayPool<T>.Shared;

    private ArrayPool<T> GetPool<T>()
        => (ArrayPool<T>)_pools.GetOrAdd(typeof(T), static (_, cap) => ArrayPool<T>.Create(DefaultMaxArrayLength, cap), _maxArraysPerBucket);

    private sealed class Scope(BuildArrayPools? previous) : IDisposable
    {
        private bool _disposed;

        public void Dispose()
        {
            if (_disposed)
                return;
            _disposed = true;
            _current.Value = previous;
        }
    }
}
