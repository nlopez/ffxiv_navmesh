using Dalamud.Game.ClientState.Conditions;
using Navmesh.Movement;
using Newtonsoft.Json;
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Numerics;
using System.Text;

namespace Navmesh.Debug;

/// <summary>
/// Thread-safe, fixed-size in-memory ring-buffer telemetry recorder for pathfinding queries,
/// IPC commands, and frame-sampled motion/landing states, with JSON export via /vnav dump or anomaly auto-dump.
/// </summary>
public sealed class PathTelemetryRecorder
{
    public const int MotionCapacity = 600;
    public const int EventCapacity = 256;
    private const int MaxStoredPoints = 96;
    private const int MaxAutoDumpFiles = 50;

    public struct MotionSample
    {
        public long TimestampUtcTicks;
        public Vector3 PlayerPos;
        public float PlayerRot;
        public Vector3 DesiredPos;
        public Vector3 Waypoint0;
        public Vector3 WaypointLast;
        public int WaypointCount;
        public byte StateFlags;
        public byte LandingFlags;
        public float Speed3D;
        public float FloorY;
        public float EsdfDist;
        public float Tolerance;
        public float DestinationTolerance;
        public float LandingStallSec;
    }

    public static class StateFlagBits
    {
        public const byte Mounted = 1 << 0;
        public const byte InFlight = 1 << 1;
        public const byte Diving = 1 << 2;
        public const byte Jumping = 1 << 3;
        public const byte IgnoreDeltaY = 1 << 4;
        public const byte MovementAllowed = 1 << 5;
        public const byte UseCustomWalkVector = 1 << 6;
        public const byte NeedsLanding = 1 << 7;
    }

    public static class LandingFlagBits
    {
        public const byte EarlyTouchdown = 1 << 0;
        public const byte CloseTouchdown = 1 << 1;
        public const byte StallNudge = 1 << 2;
        public const byte LandingTimedOut = 1 << 3;
        public const byte TouchedDownLock = 1 << 4;
        public const byte ShouldTakeOff = 1 << 5;
    }

    private sealed class TelemetryEvent
    {
        public long TimestampUtcTicks;
        public string Kind = "";
        public Dictionary<string, object?> Data = new();
    }

    private readonly object _lock = new();
    private readonly MotionSample[] _motionRing = new MotionSample[MotionCapacity];
    private int _motionWriteIdx;
    private int _motionCount;

    private readonly TelemetryEvent?[] _eventRing = new TelemetryEvent?[EventCapacity];
    private int _eventWriteIdx;
    private int _eventCount;

    private string _dumpDirectory = "";
    private DateTime _lastAutoDumpUtc = DateTime.MinValue;
    private DateTime _lastIdleStopEventUtc = DateTime.MinValue;
    private DateTime _lastPointOnFloorEventUtc = DateTime.MinValue;
    private Vector3 _lastPointOnFloorPos;
    private bool _lastPointOnFloorHadResult;

    public string DumpDirectory => _dumpDirectory;
    public string? LastDumpPath { get; private set; }

    public void Initialize(string dumpDirectory)
    {
        lock (_lock)
        {
            _dumpDirectory = dumpDirectory;
        }
    }

    public void RecordMotionSample(in MotionSample sample)
    {
        lock (_lock)
        {
            _motionRing[_motionWriteIdx] = sample;
            _motionWriteIdx = (_motionWriteIdx + 1) % MotionCapacity;
            if (_motionCount < MotionCapacity)
                ++_motionCount;
        }
    }

    public void RecordEvent(string kind, Dictionary<string, object?> data)
    {
        lock (_lock)
        {
            RecordEventLocked(DateTime.UtcNow.Ticks, kind, data);
        }
    }

    public void RecordPointOnFloor(Vector3 queryPos, bool allowUnlandable, float halfExtentXZ, Vector3? result)
    {
        var now = DateTime.UtcNow;
        bool hasResult = result.HasValue;

        lock (_lock)
        {
            bool changed = hasResult != _lastPointOnFloorHadResult
                || Vector3.DistanceSquared(queryPos, _lastPointOnFloorPos) > 0.25f
                || (now - _lastPointOnFloorEventUtc).TotalMilliseconds > 500.0;

            if (!changed)
                return;

            _lastPointOnFloorEventUtc = now;
            _lastPointOnFloorPos = queryPos;
            _lastPointOnFloorHadResult = hasResult;

            RecordEventLocked(now.Ticks, "ipc.point_on_floor", new()
            {
                ["query"] = V3(queryPos),
                ["allowUnlandable"] = allowUnlandable,
                ["halfExtentXZ"] = R3(halfExtentXZ),
                ["result"] = V3(result),
            });
        }
    }

    public void RecordIpcStop(bool wasRunning, int remainingWaypoints, Vector3? playerPos, bool inFlight)
    {
        var now = DateTime.UtcNow;

        lock (_lock)
        {
            if (!wasRunning)
            {
                if ((now - _lastIdleStopEventUtc).TotalMilliseconds < 2000.0)
                    return;
                _lastIdleStopEventUtc = now;
            }

            RecordEventLocked(now.Ticks, "ipc.stop", new()
            {
                ["wasRunning"] = wasRunning,
                ["remainingWaypoints"] = remainingWaypoints,
                ["pos"] = V3(playerPos),
                ["inFlight"] = inFlight,
            });
        }
    }

    public void RecordPathQuery(
        string kind,
        Vector3 from,
        Vector3 to,
        Vector3 targetPos,
        bool targetDispersed,
        bool flying,
        float range,
        Vector3? avoidCenter,
        float avoidRadius,
        double elapsedMs,
        bool reachedGoal,
        bool usedFallback,
        IReadOnlyList<Vector3>? rawPoints,
        IReadOnlyList<Vector3>? finalPoints)
    {
        var data = new Dictionary<string, object?>
        {
            ["from"] = V3(from),
            ["to"] = V3(to),
            ["targetPos"] = V3(targetPos),
            ["targetDispersed"] = targetDispersed,
            ["flying"] = flying,
            ["range"] = R3(range),
            ["elapsedMs"] = Math.Round(elapsedMs, 2),
            ["reachedGoal"] = reachedGoal,
            ["usedFallback"] = usedFallback,
            ["rawCount"] = rawPoints?.Count ?? 0,
            ["finalCount"] = finalPoints?.Count ?? 0,
            ["finalPoints"] = CapPoints(finalPoints),
        };

        if (avoidRadius > 0f && avoidCenter.HasValue)
        {
            data["avoidCenter"] = V3(avoidCenter);
            data["avoidRadius"] = R3(avoidRadius);
        }

        if (rawPoints != null)
            data["rawPoints"] = CapPoints(rawPoints);

        RecordEvent(kind, data);
    }

    public void RecordFollowMove(
        bool ignoreDeltaY,
        float destTolerance,
        bool alreadyOrganic,
        bool restoredFromCache,
        bool relaxedRaw,
        bool finalIsGround,
        Vector3? landingFloorPos,
        IReadOnlyList<Waypoint> waypoints)
    {
        var pts = waypoints.Count > 0 ? new List<Vector3>(waypoints.Count) : null;
        if (pts != null)
        {
            for (int i = 0; i < waypoints.Count; ++i)
                pts.Add(waypoints[i].Position);
        }

        RecordEvent("follow.move", new()
        {
            ["ignoreDeltaY"] = ignoreDeltaY,
            ["destTolerance"] = R3(destTolerance),
            ["alreadyOrganic"] = alreadyOrganic,
            ["restoredFromCache"] = restoredFromCache,
            ["relaxedRaw"] = relaxedRaw,
            ["finalIsGround"] = finalIsGround,
            ["landingFloorPos"] = V3(landingFloorPos),
            ["count"] = waypoints.Count,
            ["waypoints"] = CapPoints(pts),
        });
    }

    public string? SaveDump(NavmeshManager manager, FollowPath followPath, string note = "", string trigger = "manual")
    {
        try
        {
            string dumpDir;
            List<TelemetryEvent> eventsSnapshot;
            List<MotionSample> motionSnapshot;
            var dumpNow = DateTime.UtcNow;

            lock (_lock)
            {
                dumpDir = _dumpDirectory;
                eventsSnapshot = SnapshotEventsLocked();
                motionSnapshot = SnapshotMotionLocked();
            }

            if (string.IsNullOrWhiteSpace(dumpDir))
                return null;

            Directory.CreateDirectory(dumpDir);

            var player = Service.ObjectTable.LocalPlayer;
            var target = Service.TargetManager.Target;
            Vector3? floorPos = player != null && manager.Query != null
                ? manager.Query.FindNearestPointOnMesh(player.Position, 1.5f, 8.0f, true)
                : null;

            var activeWaypoints = new List<float[]?>(Math.Min(followPath.Waypoints.Count, MaxStoredPoints));
            if (followPath.Waypoints.Count > 0)
            {
                var wpPositions = followPath.Waypoints.Select(w => w.Position).ToList();
                var capped = CapPoints(wpPositions);
                if (capped != null)
                    activeWaypoints.AddRange(capped);
            }

            long dumpTicks = dumpNow.Ticks;
            var serializedEvents = new List<object>(eventsSnapshot.Count);
            foreach (var ev in eventsSnapshot)
            {
                serializedEvents.Add(new
                {
                    RelSec = Math.Round((ev.TimestampUtcTicks - dumpTicks) / (double)TimeSpan.TicksPerSecond, 3),
                    ev.Kind,
                    ev.Data,
                });
            }

            var serializedSamples = new List<object>(motionSnapshot.Count);
            foreach (var s in motionSnapshot)
            {
                serializedSamples.Add(new
                {
                    RelSec = Math.Round((s.TimestampUtcTicks - dumpTicks) / (double)TimeSpan.TicksPerSecond, 3),
                    Pos = V3(s.PlayerPos),
                    Rot = R3(s.PlayerRot),
                    Desired = V3(s.DesiredPos),
                    Wp0 = s.WaypointCount > 0 ? V3(s.Waypoint0) : null,
                    WpEnd = s.WaypointCount > 0 ? V3(s.WaypointLast) : null,
                    WpCount = s.WaypointCount,
                    Speed = R3(s.Speed3D),
                    FloorY = R3(s.FloorY),
                    Esdf = R3(s.EsdfDist),
                    Tol = R3(s.Tolerance),
                    DestTol = R3(s.DestinationTolerance),
                    StallSec = R3(s.LandingStallSec),
                    Flags = FormatStateFlags(s.StateFlags),
                    LandingFlags = FormatLandingFlags(s.LandingFlags),
                });
            }

            var payload = new
            {
                SchemaVersion = 1,
                Trigger = trigger,
                Note = note,
                DumpedAtUtc = dumpNow.ToString("O"),
                Zone = new
                {
                    TerritoryId = Service.ClientState.TerritoryType,
                    CurrentKey = manager.CurrentKey,
                    CachePath = manager.CurrentCachePath,
                    NavmeshReady = manager.Navmesh != null,
                    HasVolume = manager.Navmesh?.Volume != null,
                    HasEsdf2D = manager.Navmesh?.Esdf?.Has2D ?? false,
                    HasEsdf3D = manager.Navmesh?.Esdf?.Has3D ?? false,
                },
                Player = new
                {
                    Position = V3(player?.Position),
                    Rotation = player != null ? R3(player.Rotation) : null,
                    Mounted = Service.Condition[ConditionFlag.Mounted],
                    InFlight = Service.Condition[ConditionFlag.InFlight],
                    Diving = Service.Condition[ConditionFlag.Diving],
                    Jumping = Service.Condition.Any(ConditionFlag.Jumping, ConditionFlag.Jumping61),
                    FloorPos = V3(floorPos),
                    TargetName = target?.Name.ToString(),
                    TargetPos = V3(target?.Position),
                },
                ActivePath = new
                {
                    WaypointCount = followPath.Waypoints.Count,
                    followPath.IgnoreDeltaY,
                    Tolerance = R3(followPath.Tolerance),
                    DestinationTolerance = R3(followPath.DestinationTolerance),
                    followPath.MovementAllowed,
                    DesiredPosition = V3(followPath.DesiredPosition),
                    followPath.UseCustomWalkVector,
                    Waypoints = activeWaypoints,
                },
                Config = new
                {
                    Organic = Service.Config.CreateOrganicSnapshot(),
                    Service.Config.StopOnStuck,
                    StuckTolerance = R3(Service.Config.StuckTolerance),
                    Service.Config.StuckTimeoutMs,
                    Service.Config.RetryOnStuck,
                    Service.Config.AlignCameraToMovement,
                    Service.Config.CancelMoveOnUserInput,
                },
                Events = serializedEvents,
                Samples = serializedSamples,
            };

            string stamp = dumpNow.ToString("yyyyMMdd_HHmmss");
            string safeNote = SanitizeFilePart(note);
            string fileName;
            if (trigger == "auto")
            {
                string safeReason = SanitizeFilePart(string.IsNullOrEmpty(safeNote) ? "anomaly" : safeNote);
                fileName = $"auto_{stamp}_{safeReason}.json";
            }
            else
            {
                fileName = string.IsNullOrEmpty(safeNote)
                    ? $"vnav_dump_{stamp}.json"
                    : $"vnav_dump_{stamp}_{safeNote}.json";
            }

            string fullPath = Path.Combine(dumpDir, fileName);
            File.WriteAllText(fullPath, JsonConvert.SerializeObject(payload, Formatting.Indented));
            LastDumpPath = fullPath;

            if (trigger == "auto")
                PruneAutoDumps(dumpDir);

            return fullPath;
        }
        catch (Exception ex)
        {
            Service.Log.Error(ex, "[Telemetry] Failed to save dump");
            return null;
        }
    }

    public string? TryAutoDump(NavmeshManager manager, FollowPath followPath, string reason)
    {
        if (!Service.Config.AutoDumpTelemetryOnAnomaly)
            return null;

        var now = DateTime.UtcNow;
        lock (_lock)
        {
            if ((now - _lastAutoDumpUtc).TotalSeconds < 30.0)
                return null;
            _lastAutoDumpUtc = now;
        }

        return SaveDump(manager, followPath, reason, "auto");
    }

    public static float[]? V3(Vector3? v) => v.HasValue
        ? [MathF.Round(v.Value.X, 3), MathF.Round(v.Value.Y, 3), MathF.Round(v.Value.Z, 3)]
        : null;

    public static float? R3(float v) => float.IsNaN(v) || float.IsInfinity(v) ? null : MathF.Round(v, 3);

    private void RecordEventLocked(long timestampUtcTicks, string kind, Dictionary<string, object?> data)
    {
        _eventRing[_eventWriteIdx] = new TelemetryEvent
        {
            TimestampUtcTicks = timestampUtcTicks,
            Kind = kind,
            Data = data,
        };
        _eventWriteIdx = (_eventWriteIdx + 1) % EventCapacity;
        if (_eventCount < EventCapacity)
            ++_eventCount;
    }

    private List<TelemetryEvent> SnapshotEventsLocked()
    {
        var list = new List<TelemetryEvent>(_eventCount);
        int start = _eventCount == EventCapacity ? _eventWriteIdx : 0;
        for (int i = 0; i < _eventCount; ++i)
        {
            var ev = _eventRing[(start + i) % EventCapacity];
            if (ev != null)
                list.Add(ev);
        }
        return list;
    }

    private List<MotionSample> SnapshotMotionLocked()
    {
        var list = new List<MotionSample>(_motionCount);
        int start = _motionCount == MotionCapacity ? _motionWriteIdx : 0;
        for (int i = 0; i < _motionCount; ++i)
            list.Add(_motionRing[(start + i) % MotionCapacity]);
        return list;
    }

    private static List<float[]?>? CapPoints(IReadOnlyList<Vector3>? points)
    {
        if (points == null)
            return null;

        int n = points.Count;
        if (n == 0)
            return [];

        if (n <= MaxStoredPoints)
        {
            var res = new List<float[]?>(n);
            for (int i = 0; i < n; ++i)
                res.Add(V3(points[i]));
            return res;
        }

        var sampled = new List<float[]?>(MaxStoredPoints);
        for (int i = 0; i < MaxStoredPoints - 1; ++i)
        {
            int idx = (int)Math.Round(i * (double)(n - 1) / (MaxStoredPoints - 1));
            sampled.Add(V3(points[idx]));
        }
        sampled.Add(V3(points[^1]));
        return sampled;
    }

    private static string FormatStateFlags(byte flags)
    {
        if (flags == 0)
            return "";
        var sb = new StringBuilder(64);
        AppendFlag(sb, flags, StateFlagBits.Mounted, "Mounted");
        AppendFlag(sb, flags, StateFlagBits.InFlight, "InFlight");
        AppendFlag(sb, flags, StateFlagBits.Diving, "Diving");
        AppendFlag(sb, flags, StateFlagBits.Jumping, "Jumping");
        AppendFlag(sb, flags, StateFlagBits.IgnoreDeltaY, "IgnoreDeltaY");
        AppendFlag(sb, flags, StateFlagBits.MovementAllowed, "MoveAllowed");
        AppendFlag(sb, flags, StateFlagBits.UseCustomWalkVector, "CustomWalk");
        AppendFlag(sb, flags, StateFlagBits.NeedsLanding, "NeedsLanding");
        return sb.ToString();
    }

    private static string FormatLandingFlags(byte flags)
    {
        if (flags == 0)
            return "";
        var sb = new StringBuilder(64);
        AppendFlag(sb, flags, LandingFlagBits.EarlyTouchdown, "EarlyTouchdown");
        AppendFlag(sb, flags, LandingFlagBits.CloseTouchdown, "CloseTouchdown");
        AppendFlag(sb, flags, LandingFlagBits.StallNudge, "StallNudge");
        AppendFlag(sb, flags, LandingFlagBits.LandingTimedOut, "LandingTimedOut");
        AppendFlag(sb, flags, LandingFlagBits.TouchedDownLock, "TouchedDownLock");
        AppendFlag(sb, flags, LandingFlagBits.ShouldTakeOff, "ShouldTakeOff");
        return sb.ToString();
    }

    private static void AppendFlag(StringBuilder sb, byte flags, byte mask, string name)
    {
        if ((flags & mask) == 0)
            return;
        if (sb.Length > 0)
            sb.Append(',');
        sb.Append(name);
    }

    private static string SanitizeFilePart(string input)
    {
        if (string.IsNullOrWhiteSpace(input))
            return "";

        var sb = new StringBuilder(Math.Min(input.Length, 48));
        bool lastUnderscore = false;
        foreach (char c in input.Trim())
        {
            if (sb.Length >= 48)
                break;

            if (char.IsLetterOrDigit(c) || c == '-' || c == '_')
            {
                sb.Append(c);
                lastUnderscore = false;
            }
            else if (!lastUnderscore)
            {
                sb.Append('_');
                lastUnderscore = true;
            }
        }
        return sb.ToString().Trim('_');
    }

    private static void PruneAutoDumps(string dumpDir)
    {
        try
        {
            var files = new DirectoryInfo(dumpDir)
                .GetFiles("auto_*.json")
                .OrderByDescending(f => f.CreationTimeUtc)
                .Skip(MaxAutoDumpFiles);
            foreach (var f in files)
                f.Delete();
        }
        catch
        {
            // Ignore cleanup errors
        }
    }
}
