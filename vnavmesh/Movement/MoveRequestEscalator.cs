using System;
using System.Numerics;

namespace Navmesh.Movement;

/// <summary>
/// Repeat-request escalation for range moves (PathfindAndMoveCloseTo). Some callers (gatherers, quest helpers) ask
/// for "within range of P" and then judge arrival against something else (the node / NPC itself). If they keep
/// re-issuing the same request while we are idle and already where that request would leave us, they are evidently
/// unsatisfied, so step closer instead of answering with a zero-length path forever:
///   level 1 - go to P exactly (range 0);
///   level 2 - go to a standing spot just outside the hitbox of the anchor object next to P.
/// Pure logic (no Dalamud): the caller supplies the clock, player state and anchor lookup.
/// </summary>
public sealed class MoveRequestEscalator
{
    public readonly record struct Decision(Vector3 Dest, float Range, int Level, bool EscalatedNow);

    public const double SameRequestWindowSec = 4.0;
    public const float SameDestTolerance = 0.75f;
    public const int RepeatsPerLevel = 2;
    public const float EscalatedArrivalTolerance = 0.75f;

    private readonly Func<Vector3, ArrivalAnchorInfo?> _anchorLookup;
    private Vector3 _lastDest;
    private float _lastRange;
    private double _lastTimeSec = double.NegativeInfinity;
    private int _repeatNoOpCount;
    private Vector3 _escalatedTarget;

    public int Level { get; private set; }

    public MoveRequestEscalator(Func<Vector3, ArrivalAnchorInfo?> anchorLookup)
    {
        _anchorLookup = anchorLookup;
    }

    public void Reset()
    {
        _lastTimeSec = double.NegativeInfinity;
        _repeatNoOpCount = 0;
        Level = 0;
    }

    public Decision Apply(double nowSec, Vector3 playerPos, bool followIdle, Vector3 dest, float range)
    {
        bool sameRequest = nowSec - _lastTimeSec <= SameRequestWindowSec
            && Vector3.Distance(dest, _lastDest) <= SameDestTolerance
            && MathF.Abs(range - _lastRange) <= 0.5f;
        _lastTimeSec = nowSec;
        _lastDest = dest;
        _lastRange = range;

        if (!sameRequest || range <= 0f)
        {
            _repeatNoOpCount = 0;
            Level = 0;
            return new(dest, range, 0, false);
        }

        bool escalatedNow = false;
        var currentTarget = Level == 0 ? dest : _escalatedTarget;
        float currentTolerance = Level == 0 ? range : EscalatedArrivalTolerance;
        if (followIdle && Vector3.Distance(playerPos, currentTarget) <= currentTolerance + 0.25f)
        {
            // The previous identical request already completed here and the caller asked again.
            if (++_repeatNoOpCount >= RepeatsPerLevel && Level < 2)
            {
                _repeatNoOpCount = 0;
                escalatedNow = true;
                if (Level == 0)
                {
                    Level = 1;
                    _escalatedTarget = dest;
                }
                else
                {
                    Level = 2;
                    if (_anchorLookup(dest) is { } anchor && ComputeAnchorApproach(playerPos, dest, anchor) is { } approach)
                        _escalatedTarget = approach;
                }
            }
        }

        return Level == 0 ? new(dest, range, 0, escalatedNow) : new(_escalatedTarget, 0f, Level, escalatedNow);
    }

    /// <summary>Standing spot just outside the anchor's hitbox, on the caller's side of it; null if P is already that close.</summary>
    public static Vector3? ComputeAnchorApproach(Vector3 playerPos, Vector3 dest, in ArrivalAnchorInfo anchor)
    {
        if (anchor.Kind == ArrivalAnchorKind.DestinationSpot)
            return null;

        float standDist = StandDistance(anchor);
        var dir = new Vector2(dest.X - anchor.Position.X, dest.Z - anchor.Position.Z);
        if (dir.LengthSquared() < 0.01f)
            dir = new Vector2(playerPos.X - anchor.Position.X, playerPos.Z - anchor.Position.Z);
        float len = dir.Length();
        if (len <= standDist + 0.1f)
            return null;
        dir /= len;
        return new Vector3(anchor.Position.X + dir.X * standDist, dest.Y, anchor.Position.Z + dir.Y * standDist);
    }

    public static float StandDistance(in ArrivalAnchorInfo anchor)
        => MathF.Max(1.0f, Math.Clamp(anchor.HitboxRadius, 0f, 2.2f) + 0.6f);
}
