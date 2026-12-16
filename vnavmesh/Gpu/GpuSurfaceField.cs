using System;
using System.Numerics;

namespace Navmesh.Gpu;

/// <summary>
/// Per-cell sorted merged span surface semantics produced by the orthographic GPU voxelizer,
/// preserving exact surface normals, intra-cell normal dispersion, and floating-point top height
/// for terrain desire-path roughness and curb height baking.
/// </summary>
public sealed class GpuSurfaceField
{
    public readonly struct SpanSemantics(int smin, int smax, Vector3 normal, float intraNormalVar, float preciseMaxY)
    {
        public readonly int Smin = smin;
        public readonly int Smax = smax;
        public readonly Vector3 Normal = normal;
        public readonly float IntraNormalVar = intraNormalVar;
        public readonly float PreciseMaxY = preciseMaxY;
    }

    public int Width { get; }
    public int Height { get; }
    public float CellSize { get; }
    public float CellHeight { get; }
    public float BoundsMinY { get; }
    public uint[] CellRanges { get; }
    public SpanSemantics[] Spans { get; }

    public GpuSurfaceField(
        int width,
        int height,
        float cellSize,
        float cellHeight,
        float boundsMinY,
        uint[] cellRanges,
        SpanSemantics[] spans)
    {
        Width = width;
        Height = height;
        CellSize = cellSize;
        CellHeight = cellHeight;
        BoundsMinY = boundsMinY;
        CellRanges = cellRanges;
        Spans = spans;
    }

    public bool TryFindSpanSemantics(int gx, int gz, int compactSpanY, out SpanSemantics sem)
    {
        sem = default;
        if ((uint)gx >= (uint)Width || (uint)gz >= (uint)Height)
            return false;

        uint packed = CellRanges[gz * Width + gx];
        int count = (int)(packed & 0xFFu);
        if (count <= 0)
            return false;

        int offset = (int)(packed >> 8);
        int end = Math.Min(Spans.Length, offset + count);
        int bestDelta = int.MaxValue;
        int bestIdx = -1;

        for (int i = offset; i < end; ++i)
        {
            int delta = Math.Abs(Spans[i].Smax - compactSpanY);
            if (delta <= 2 && delta < bestDelta)
            {
                bestDelta = delta;
                bestIdx = i;
                if (delta == 0)
                    break;
            }
        }

        if (bestIdx < 0)
            return false;

        sem = Spans[bestIdx];
        return true;
    }
}
