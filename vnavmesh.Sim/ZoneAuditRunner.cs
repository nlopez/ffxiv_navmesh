using DotRecast.Detour;
using Navmesh;
using Navmesh.NavVolume;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Numerics;

namespace vnavmesh.Sim;

public sealed class ZoneAuditRecord
{
    public string CacheFile { get; set; } = "";
    public long SizeBytes { get; set; }
    public double LoadMs { get; set; }
    public int Tiles { get; set; }
    public int WalkablePolys { get; set; }
    public bool HasVolume { get; set; }
    public bool HasEsdf2D { get; set; }
    public bool HasEsdf3D { get; set; }
    public int SampledPoints { get; set; }
    public int SolidGround { get; set; }
    public int Covered { get; set; }
    public int NoVoxelSnap { get; set; }
    public int UnderFloorSnap { get; set; }
    public int AboveRoofSnap { get; set; }
    public int FarSnap { get; set; }
    public int IsolatedPocket { get; set; }
    public int TightEsdf { get; set; }
    public float AvgSnapDist { get; set; }
    public float MaxSnapDist { get; set; }
    public float HazardScore { get; set; }
}

public sealed class AuditSummary
{
    public int ZonesScanned { get; set; }
    public int ZonesFailed { get; set; }
    public int ZonesWithVolume { get; set; }
    public int ZonesWithEsdf2D { get; set; }
    public int ZonesWithEsdf3D { get; set; }
    public int TotalSampledPoints { get; set; }
    public int TotalSolidGround { get; set; }
    public int TotalCovered { get; set; }
    public int TotalNoVoxelSnap { get; set; }
    public int TotalUnderFloorSnap { get; set; }
    public int TotalAboveRoofSnap { get; set; }
    public int TotalFarSnap { get; set; }
    public int TotalIsolatedPocket { get; set; }
    public int TotalTightEsdf { get; set; }
    public List<ZoneAuditRecord> Zones { get; set; } = [];
}

public static class ZoneAuditRunner
{
    private const int DefaultSamplesPerZone = 400;

    public static AuditSummary Run(SimOptions opts, MeshLoader loader)
    {
        var summary = new AuditSummary();
        var entries = loader.ListAllZoneMeshes(opts.ZoneFilter, opts.MaxZones);
        Console.WriteLine($"[audit] Scanning {entries.Count} zone navmesh(es) (seed={opts.Seed})...");

        if (entries.Count == 0)
            return summary;

        for (int idx = 0; idx < entries.Count; ++idx)
        {
            var entry = entries[idx];
            Navmesh.Navmesh mesh;
            double loadMs;
            try
            {
                (mesh, loadMs) = loader.Load(entry.FullPath);
            }
            catch (Exception ex)
            {
                summary.ZonesFailed++;
                Console.Error.WriteLine($"[warn] Failed loading '{entry.FileName}': {ex.Message}");
                continue;
            }

            var rec = AuditZone(entry, mesh, loadMs, opts.Seed);
            summary.Zones.Add(rec);
            summary.ZonesScanned++;
            if (rec.HasVolume) summary.ZonesWithVolume++;
            if (rec.HasEsdf2D) summary.ZonesWithEsdf2D++;
            if (rec.HasEsdf3D) summary.ZonesWithEsdf3D++;
            summary.TotalSampledPoints += rec.SampledPoints;
            summary.TotalSolidGround += rec.SolidGround;
            summary.TotalCovered += rec.Covered;
            summary.TotalNoVoxelSnap += rec.NoVoxelSnap;
            summary.TotalUnderFloorSnap += rec.UnderFloorSnap;
            summary.TotalAboveRoofSnap += rec.AboveRoofSnap;
            summary.TotalFarSnap += rec.FarSnap;
            summary.TotalIsolatedPocket += rec.IsolatedPocket;
            summary.TotalTightEsdf += rec.TightEsdf;

            Console.WriteLine($"[audit] {idx + 1}/{entries.Count} {rec.CacheFile} tiles={rec.Tiles} polys={rec.WalkablePolys} vol={(rec.HasVolume ? "Y" : "N")} e3d={(rec.HasEsdf3D ? "Y" : "N")} haz={rec.HazardScore:F1}");
        }

        PrintSummary(summary);
        return summary;
    }

    private static ZoneAuditRecord AuditZone(ZoneMeshEntry entry, Navmesh.Navmesh mesh, double loadMs, int seed)
    {
        var rec = new ZoneAuditRecord
        {
            CacheFile = entry.FileName,
            SizeBytes = entry.SizeBytes,
            LoadMs = Math.Round(loadMs, 2),
            HasVolume = mesh.Volume != null,
            HasEsdf2D = mesh.Esdf?.Has2D ?? false,
            HasEsdf3D = mesh.Esdf?.Has3D ?? false,
        };

        var navMesh = mesh.Mesh;
        var volume = mesh.Volume;
        var esdf = mesh.Esdf;
        var query = new NavmeshQuery(mesh);

        // Count tiles and collect walkable polygon refs across all tiles
        int maxTiles = navMesh.GetMaxTiles();
        int tileCount = 0;
        var walkablePolys = new List<(DtMeshTile Tile, DtPoly Poly)>(4096);

        for (int ti = 0; ti < maxTiles; ++ti)
        {
            var tile = navMesh.GetTile(ti);
            if (tile?.data?.header == null || tile.data.polys == null)
                continue;

            tileCount++;
            int polyCount = tile.data.header.polyCount;
            for (int pi = 0; pi < polyCount; ++pi)
            {
                var poly = tile.data.polys[pi];
                if (poly == null || poly.vertCount < 3)
                    continue;
                if (poly.GetPolyType() == DtPolyTypes.DT_POLYTYPE_OFFMESH_CONNECTION)
                    continue;
                if ((poly.flags & Navmesh.Navmesh.FLAG_UNREACHABLE) != 0)
                    continue;

                walkablePolys.Add((tile, poly));
            }
        }

        rec.Tiles = tileCount;
        rec.WalkablePolys = walkablePolys.Count;

        if (walkablePolys.Count == 0)
            return rec;

        int zoneSeed = seed ^ StringComparer.OrdinalIgnoreCase.GetHashCode(entry.FileName);
        var rng = new Random(zoneSeed);
        int targetSamples = Math.Min(DefaultSamplesPerZone, walkablePolys.Count);

        // Partial Fisher-Yates shuffle to pick deterministic uniformly distributed walkable polygons across all tiles
        var picked = new int[targetSamples];
        var indices = new int[walkablePolys.Count];
        for (int i = 0; i < indices.Length; ++i)
            indices[i] = i;
        for (int i = 0; i < targetSamples; ++i)
        {
            int j = rng.Next(i, indices.Length);
            (indices[i], indices[j]) = (indices[j], indices[i]);
            picked[i] = indices[i];
        }

        double snapDistSum = 0.0;
        int snapDistCount = 0;
        float maxSnapDist = 0f;

        for (int s = 0; s < targetSamples; ++s)
        {
            var (tile, poly) = walkablePolys[picked[s]];
            var p = SamplePolyInteriorPoint(tile, poly, rng);
            var pProbe = p + new Vector3(0f, 0.2f, 0f);
            rec.SampledPoints++;

            if (volume != null)
            {
                var (vox, empty) = volume.FindLeafVoxel(pProbe);
                if (vox != VoxelMap.InvalidVoxel && !empty)
                    rec.SolidGround++;

                if (IsCoveredOverhead(volume, p))
                    rec.Covered++;

                ulong snappedVox = query.FindNearestVolumeVoxel(pProbe);
                if (snappedVox == VoxelMap.InvalidVoxel)
                {
                    rec.NoVoxelSnap++;
                }
                else
                {
                    var snappedPos = VoxelSearch.FindClosestVoxelPoint(volume, snappedVox, pProbe, 0f);
                    float dist = Vector3.Distance(p, snappedPos);
                    float dy = snappedPos.Y - p.Y;
                    snapDistSum += dist;
                    snapDistCount++;
                    if (dist > maxSnapDist)
                        maxSnapDist = dist;

                    if (dy < -0.5f)
                        rec.UnderFloorSnap++;
                    if (dy > 2.5f)
                        rec.AboveRoofSnap++;
                    if (dist > 2.5f)
                        rec.FarSnap++;
                    if (VoxelSearch.IsIsolatedVoxelPocket(volume, snappedVox))
                        rec.IsolatedPocket++;
                }
            }

            if (esdf != null && esdf.Has3D && esdf.Sample3DDistance(p + new Vector3(0f, 1.5f, 0f), out float esdfDist))
            {
                if (esdfDist < 1.2f)
                    rec.TightEsdf++;
            }
        }

        rec.AvgSnapDist = snapDistCount > 0 ? MathF.Round((float)(snapDistSum / snapDistCount), 3) : 0f;
        rec.MaxSnapDist = MathF.Round(maxSnapDist, 3);

        // Composite hazard score normalized per 100 samples (higher = riskier zone for flight/landing)
        float invN = rec.SampledPoints > 0 ? 100f / rec.SampledPoints : 0f;
        float score =
            rec.NoVoxelSnap * invN * 4.0f +
            rec.UnderFloorSnap * invN * 3.5f +
            rec.IsolatedPocket * invN * 3.0f +
            rec.SolidGround * invN * 2.5f +
            rec.FarSnap * invN * 2.0f +
            rec.AboveRoofSnap * invN * 1.8f +
            rec.TightEsdf * invN * 0.6f +
            rec.Covered * invN * 0.4f;
        rec.HazardScore = MathF.Round(score, 2);

        return rec;
    }

    internal static bool IsCoveredOverhead(VoxelMap volume, Vector3 groundPos)
    {
        for (float dy = 1.5f; dy <= 12.0f; dy += 1.0f)
        {
            var probe = new Vector3(groundPos.X, groundPos.Y + dy, groundPos.Z);
            var (vox, empty) = volume.FindLeafVoxel(probe);
            if (vox != VoxelMap.InvalidVoxel && !empty)
                return true;
        }
        return false;
    }

    internal static Vector3 SamplePolyInteriorPoint(DtMeshTile tile, DtPoly poly, Random rng)
    {
        var verts = tile.data.verts;
        int n = poly.vertCount;
        // Random convex combination of vertices (guaranteed inside convex Detour polygon)
        Span<float> weights = stackalloc float[Math.Min(n, 16)];
        int count = weights.Length;
        if (rng.NextDouble() < 0.35)
        {
            // Centroid
            float cx = 0f, cy = 0f, cz = 0f;
            for (int i = 0; i < n; ++i)
            {
                int vi = poly.verts[i] * 3;
                cx += verts[vi];
                cy += verts[vi + 1];
                cz += verts[vi + 2];
            }
            float inv = 1f / n;
            return new Vector3(cx * inv, cy * inv, cz * inv);
        }

        float wSum = 0f;
        for (int i = 0; i < count; ++i)
        {
            float w = (float)rng.NextDouble() + 0.1f;
            weights[i] = w;
            wSum += w;
        }

        float x = 0f, y = 0f, z = 0f;
        for (int i = 0; i < count; ++i)
        {
            int vi = poly.verts[i] * 3;
            float w = weights[i] / wSum;
            x += verts[vi] * w;
            y += verts[vi + 1] * w;
            z += verts[vi + 2] * w;
        }
        return new Vector3(x, y, z);
    }

    private static void PrintSummary(AuditSummary summary)
    {
        Console.WriteLine();
        Console.WriteLine("=== TOP 25 HIGHEST-HAZARD ZONES ===");
        Console.WriteLine($"{"#",-3} {"CacheFile",-42} {"Polys",6} {"V/E",3} {"Solid",5} {"Cov",4} {"NoVx",4} {"UndF",4} {"AbvR",4} {"Far",4} {"Iso",4} {"TgtE",4} {"Haz",6}");
        Console.WriteLine(new string('-', 118));

        var top = summary.Zones.OrderByDescending(z => z.HazardScore).ThenByDescending(z => z.WalkablePolys).Take(25).ToList();
        for (int i = 0; i < top.Count; ++i)
        {
            var z = top[i];
            string name = z.CacheFile.Length > 40 ? z.CacheFile[..40] : z.CacheFile;
            string flags = $"{(z.HasVolume ? "Y" : "-")}/{(z.HasEsdf3D ? "3" : (z.HasEsdf2D ? "2" : "-"))}";
            Console.WriteLine($"{i + 1,-3} {name,-42} {z.WalkablePolys,6} {flags,3} {z.SolidGround,5} {z.Covered,4} {z.NoVoxelSnap,4} {z.UnderFloorSnap,4} {z.AboveRoofSnap,4} {z.FarSnap,4} {z.IsolatedPocket,4} {z.TightEsdf,4} {z.HazardScore,6:F1}");
        }

        Console.WriteLine();
        Console.WriteLine("=== OVERALL ZONE AUDIT SUMMARY ===");
        Console.WriteLine($"Zones scanned: {summary.ZonesScanned} (load failures: {summary.ZonesFailed})");
        Console.WriteLine($"Features:      Volume={summary.ZonesWithVolume}  Esdf2D={summary.ZonesWithEsdf2D}  Esdf3D={summary.ZonesWithEsdf3D}");
        int n = Math.Max(1, summary.TotalSampledPoints);
        Console.WriteLine($"Samples:       {summary.TotalSampledPoints}");
        Console.WriteLine($"  SolidGround:    {summary.TotalSolidGround,6} ({100.0 * summary.TotalSolidGround / n:F2}%)");
        Console.WriteLine($"  Covered:        {summary.TotalCovered,6} ({100.0 * summary.TotalCovered / n:F2}%)");
        Console.WriteLine($"  NoVoxelSnap:    {summary.TotalNoVoxelSnap,6} ({100.0 * summary.TotalNoVoxelSnap / n:F2}%)");
        Console.WriteLine($"  UnderFloorSnap: {summary.TotalUnderFloorSnap,6} ({100.0 * summary.TotalUnderFloorSnap / n:F2}%)");
        Console.WriteLine($"  AboveRoofSnap:  {summary.TotalAboveRoofSnap,6} ({100.0 * summary.TotalAboveRoofSnap / n:F2}%)");
        Console.WriteLine($"  FarSnap:        {summary.TotalFarSnap,6} ({100.0 * summary.TotalFarSnap / n:F2}%)");
        Console.WriteLine($"  IsolatedPocket: {summary.TotalIsolatedPocket,6} ({100.0 * summary.TotalIsolatedPocket / n:F2}%)");
        Console.WriteLine($"  TightEsdf:      {summary.TotalTightEsdf,6} ({100.0 * summary.TotalTightEsdf / n:F2}%)");
    }
}
