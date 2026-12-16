using System;
using System.IO;
using System.IO.MemoryMappedFiles;
using System.Security.Cryptography;
using System.Text;
using System.Threading;

namespace Navmesh;

/// <summary>
/// Cross-process shared navmesh cache with single-flight Mutex coordination,
/// live memory-mapped progress mirroring, atomic temp-file writes, and legacy cache promotion.
/// </summary>
public static class SharedMeshCache
{
    public static string DefaultSharedCacheDirectory =>
        Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "vnavmesh", "meshcache");

    public static readonly uint DefaultBuildConfigFingerprint = ComputeBuildConfigFingerprint(
        enableGpuVoxel: true,
        gpuCellSize: 0.25f,
        gpuCellHeight: 0.125f,
        enableEsdf: true,
        enableLedgeDrops: true);

    public static DirectoryInfo ResolveCacheDirectory(DirectoryInfo legacyDir, bool useShared, string? customSharedDir)
    {
        if (!useShared)
        {
            legacyDir.Create();
            return legacyDir;
        }

        DirectoryInfo dir;
        if (!string.IsNullOrWhiteSpace(customSharedDir))
        {
            try
            {
                dir = new DirectoryInfo(customSharedDir.Trim());
                dir.Create();
                return dir;
            }
            catch
            {
                // Fall back to default shared cache directory if user provided an invalid path.
            }
        }

        dir = new DirectoryInfo(DefaultSharedCacheDirectory);
        dir.Create();
        return dir;
    }

    public static uint ComputeBuildConfigFingerprint(
        bool enableGpuVoxel,
        float gpuCellSize,
        float gpuCellHeight,
        bool enableEsdf,
        bool enableLedgeDrops)
    {
        int csQ = enableGpuVoxel ? (int)MathF.Round(Math.Clamp(gpuCellSize, 0.08f, 0.25f) * 1000f) : 250;
        int chQ = enableGpuVoxel ? (int)MathF.Round(Math.Clamp(gpuCellHeight, 0.05f, 0.25f) * 1000f) : 250;

        uint h = 2166136261u;
        static void Mix(ref uint hash, uint v)
        {
            hash ^= v;
            hash *= 16777619u;
        }

        Mix(ref h, enableGpuVoxel ? 1u : 0u);
        Mix(ref h, (uint)csQ);
        Mix(ref h, (uint)chQ);
        Mix(ref h, enableEsdf ? 1u : 0u);
        Mix(ref h, enableLedgeDrops ? 1u : 0u);
        return h;
    }

    public static string GetCacheFileName(string cacheKey, uint configFingerprint) =>
        configFingerprint == DefaultBuildConfigFingerprint
            ? $"{cacheKey}.navmesh"
            : $"{cacheKey}__cfg{configFingerprint:X8}.navmesh";

    public static Navmesh GetOrBuild(
        DirectoryInfo activeCacheDir,
        DirectoryInfo? legacyCacheDir,
        string cacheFileName,
        int expectedCustomizationVersion,
        bool allowLoadFromCache,
        Action<float>? reportProgress,
        Func<Action<float>, CancellationToken, Navmesh> buildFunc,
        CancellationToken cancel,
        Action<string>? log = null)
    {
        activeCacheDir.Create();
        var finalPath = Path.Combine(activeCacheDir.FullName, cacheFileName);

        // 1. Lock-free fast path from active cache directory
        if (allowLoadFromCache && TryLoadFromFile(finalPath, expectedCustomizationVersion, out var fastMesh, log))
            return fastMesh!;

        // 2. Check legacy per-profile cache directory and promote to shared cache if found
        if (allowLoadFromCache && legacyCacheDir != null && !PathsEqual(legacyCacheDir.FullName, activeCacheDir.FullName))
        {
            var legacyPath = Path.Combine(legacyCacheDir.FullName, cacheFileName);
            if (File.Exists(legacyPath) && TryLoadFromFile(legacyPath, expectedCustomizationVersion, out var legacyMesh, log))
            {
                try
                {
                    WriteAtomic(finalPath, legacyMesh!);
                    log?.Invoke($"Promoted legacy cache '{legacyPath}' -> '{finalPath}'");
                }
                catch (Exception ex)
                {
                    log?.Invoke($"Non-fatal failure promoting legacy cache '{legacyPath}': {ex.Message}");
                }
                return legacyMesh!;
            }
        }

        cancel.ThrowIfCancellationRequested();

        // 3. Cross-process single-flight Mutex coordination (strictly synchronous on this thread)
        var hash = ComputePathHash(finalPath);
        using var mutex = new Mutex(false, $"Local\\vnavmesh_build_{hash}");
        var progName = $"Local\\vnavmesh_prog_{hash}";
        WaitHandle[] handles = [mutex, cancel.WaitHandle];

        bool acquired = false;
        try
        {
            while (!acquired)
            {
                int idx;
                try
                {
                    idx = WaitHandle.WaitAny(handles, 50);
                }
                catch (AbandonedMutexException)
                {
                    acquired = true;
                    log?.Invoke("Previous builder process exited unexpectedly; taking over build");
                    break;
                }

                if (idx == 0)
                {
                    acquired = true;
                    break;
                }

                if (idx == 1)
                {
                    cancel.ThrowIfCancellationRequested();
                }

                // Timeout waiting on another process: mirror its build progress
                if (TryReadSharedProgress(progName, out float sharedProg))
                    reportProgress?.Invoke(Math.Clamp(sharedProg, 0f, 0.99f));
            }

            cancel.ThrowIfCancellationRequested();

            // Double-check cache after acquiring the mutex (another character may have just finished writing it)
            if (allowLoadFromCache && TryLoadFromFile(finalPath, expectedCustomizationVersion, out var doubleChecked, log))
            {
                log?.Invoke($"Reused cache built by another instance: {finalPath}");
                return doubleChecked!;
            }

            MemoryMappedFile? mmf = null;
            MemoryMappedViewAccessor? accessor = null;
            try
            {
                mmf = MemoryMappedFile.CreateOrOpen(progName, 16);
                accessor = mmf.CreateViewAccessor(0, 16);
                WriteSharedProgress(accessor, Environment.ProcessId, 0f);
            }
            catch
            {
                accessor?.Dispose();
                mmf?.Dispose();
                accessor = null;
                mmf = null;
            }

            try
            {
                int pid = Environment.ProcessId;
                var built = buildFunc(p =>
                {
                    float clamped = Math.Clamp(p, 0f, 1f);
                    reportProgress?.Invoke(clamped);
                    WriteSharedProgress(accessor, pid, clamped);
                }, cancel);

                cancel.ThrowIfCancellationRequested();

                try
                {
                    log?.Invoke($"Writing shared cache: {finalPath}");
                    WriteAtomic(finalPath, built);
                }
                catch (Exception ex) when (ex is not OperationCanceledException)
                {
                    log?.Invoke($"Warning: failed to write cache '{finalPath}': {ex}");
                }

                WriteSharedProgress(accessor, pid, 1.0f);
                return built;
            }
            finally
            {
                accessor?.Dispose();
                mmf?.Dispose();
            }
        }
        finally
        {
            if (acquired)
            {
                try
                {
                    mutex.ReleaseMutex();
                }
                catch
                {
                    // Ignore release issues if thread state is tearing down
                }
            }
        }
    }

    private static bool TryLoadFromFile(string path, int expectedCustomizationVersion, out Navmesh? mesh, Action<string>? log)
    {
        mesh = null;
        if (!File.Exists(path))
            return false;

        try
        {
            log?.Invoke($"Loading cache: {path}");
            using var stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read | FileShare.Delete, 65536, FileOptions.SequentialScan);
            using var reader = new BinaryReader(stream);
            mesh = Navmesh.Deserialize(reader, expectedCustomizationVersion);
            return true;
        }
        catch (Exception ex)
        {
            log?.Invoke($"Failed to load cache '{path}': {ex.Message}");
            mesh = null;
            return false;
        }
    }

    private static void WriteAtomic(string finalPath, Navmesh mesh)
    {
        var dir = Path.GetDirectoryName(finalPath);
        if (!string.IsNullOrEmpty(dir))
            Directory.CreateDirectory(dir);

        var tmpPath = $"{finalPath}.{Environment.ProcessId}.{Guid.NewGuid():N}.tmp";
        try
        {
            using (var stream = new FileStream(tmpPath, FileMode.CreateNew, FileAccess.Write, FileShare.None, 65536))
            using (var writer = new BinaryWriter(stream))
            {
                mesh.Serialize(writer);
                writer.Flush();
                stream.Flush();
            }

            const int maxAttempts = 5;
            for (int attempt = 0; attempt < maxAttempts; ++attempt)
            {
                try
                {
                    File.Move(tmpPath, finalPath, overwrite: true);
                    return;
                }
                catch (Exception ex) when (attempt + 1 < maxAttempts && (ex is IOException || ex is UnauthorizedAccessException))
                {
                    Thread.Sleep(15);
                }
            }
        }
        catch
        {
            try
            {
                if (File.Exists(tmpPath))
                    File.Delete(tmpPath);
            }
            catch
            {
                // Ignore cleanup error
            }
            throw;
        }
    }

    private static void WriteSharedProgress(MemoryMappedViewAccessor? accessor, int pid, float progress)
    {
        if (accessor == null)
            return;
        try
        {
            accessor.Write(0, pid);
            accessor.Write(4, progress);
            accessor.Write(8, DateTime.UtcNow.Ticks);
        }
        catch
        {
            // Ignore transient MMF errors
        }
    }

    private static bool TryReadSharedProgress(string progName, out float progress)
    {
        progress = -1f;
        try
        {
            using var mmf = MemoryMappedFile.OpenExisting(progName, MemoryMappedFileRights.Read);
            using var accessor = mmf.CreateViewAccessor(0, 16, MemoryMappedFileAccess.Read);
            float p = accessor.ReadSingle(4);
            long ticks = accessor.ReadInt64(8);
            if (!float.IsFinite(p) || p < 0f || p > 1f)
                return false;
            // Ignore stale progress entries older than 10 minutes
            if (ticks <= 0 || (DateTime.UtcNow.Ticks - ticks) > TimeSpan.TicksPerMinute * 10)
                return false;
            progress = p;
            return true;
        }
        catch (FileNotFoundException)
        {
            return false;
        }
        catch (UnauthorizedAccessException)
        {
            return false;
        }
        catch
        {
            return false;
        }
    }

    private static string ComputePathHash(string path)
    {
        var normalized = Path.GetFullPath(path).ToLowerInvariant();
        var bytes = SHA256.HashData(Encoding.UTF8.GetBytes(normalized));
        return Convert.ToHexString(bytes, 0, 8);
    }

    private static bool PathsEqual(string a, string b) =>
        string.Equals(
            Path.GetFullPath(a).TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar),
            Path.GetFullPath(b).TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar),
            StringComparison.OrdinalIgnoreCase);
}
