using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;

using System.Numerics;

namespace vnavmesh.Sim;

public sealed class SimOptions
{
    public string Command { get; set; } = "replay";
    public List<string> DumpPaths { get; } = [];
    public List<string> MeshDirs { get; } = [];
    public string? ZoneFilter { get; set; }
    public int? MaxZones { get; set; }
    public int PairsPerZone { get; set; } = 60;
    public int Seed { get; set; } = 1337;
    public bool TerminalOnly { get; set; }
    public string? ReportPath { get; set; }
    public bool Verbose { get; set; }
    public int KeepCacheCount { get; set; } = 4;
    public Vector3? FromPos { get; set; }
    public Vector3? ToPos { get; set; }
    public bool Ground { get; set; }
    public bool ShowHelp { get; set; }

    public static SimOptions Parse(string[] args)
    {
        var opts = new SimOptions();
        int i = 0;

        if (args.Length > 0 && !args[0].StartsWith('-'))
        {
            var cmd = args[0].ToLowerInvariant();
            opts.Command = cmd switch
            {
                "replay" or "audit" or "fuzz" or "sim" or "arrival" or "all" => cmd,
                _ => throw new ArgumentException($"Unknown command '{args[0]}'. Expected: replay | audit | fuzz | sim | arrival | all"),
            };
            i = 1;
        }

        while (i < args.Length)
        {
            string arg = args[i++];
            switch (arg)
            {
                case "-h":
                case "--help":
                    opts.ShowHelp = true;
                    break;
                case "--dumps":
                    opts.DumpPaths.Add(RequireValue(args, ref i, arg));
                    break;
                case "--meshes":
                    opts.MeshDirs.Add(RequireValue(args, ref i, arg));
                    break;
                case "--zone":
                    opts.ZoneFilter = RequireValue(args, ref i, arg);
                    break;
                case "--max-zones":
                    opts.MaxZones = int.Parse(RequireValue(args, ref i, arg));
                    break;
                case "--pairs":
                    opts.PairsPerZone = int.Parse(RequireValue(args, ref i, arg));
                    break;
                case "--seed":
                    opts.Seed = int.Parse(RequireValue(args, ref i, arg));
                    break;
                case "--terminal-only":
                    opts.TerminalOnly = true;
                    break;
                case "--report":
                    opts.ReportPath = RequireValue(args, ref i, arg);
                    break;
                case "--verbose":
                case "-v":
                    opts.Verbose = true;
                    break;
                case "--cache-size":
                    opts.KeepCacheCount = int.Parse(RequireValue(args, ref i, arg));
                    break;
                case "--from":
                    opts.FromPos = KinematicSimRunner.ParseVec3(RequireValue(args, ref i, arg));
                    break;
                case "--to":
                    opts.ToPos = KinematicSimRunner.ParseVec3(RequireValue(args, ref i, arg));
                    break;
                case "--ground":
                    opts.Ground = true;
                    break;
                default:
                    throw new ArgumentException($"Unknown argument: {arg}");
            }
        }

        return opts;
    }

    private static string RequireValue(string[] args, ref int index, string flag)
    {
        if (index >= args.Length)
            throw new ArgumentException($"Missing value for {flag}");
        return args[index++];
    }

    public static void PrintHelp()
    {
        Console.WriteLine("""
            vnavmesh.Sim - Offline simulation, dump replay, and invariant harness

            Usage:
              vnavmesh.Sim [replay|audit|fuzz|sim|arrival|all] [options]

            arrival: range-arrival regression scenarios near gathering nodes / NPCs / objects (exit 1 on failure)

            Options:
              --dumps <path>      Dump file or directory (repeatable; auto-discovers if omitted)
              --meshes <dir>      Navmesh cache directory (repeatable; auto-discovers if omitted)
              --zone <substring>  Filter by cache filename or territory ID
              --max-zones <N>     Limit number of zones processed
              --pairs <N>         Number of query pairs per zone for fuzz (default: 60)
              --seed <int>        RNG seed (default: 1337)
              --terminal-only     Replay only the last query in each dump file
              --report <path>     Write structured JSON report to <path>
              --cache-size <N>    Max navmeshes kept in bounded LRU cache (default: 4)
              --from <x,y,z>      Start position for single-query `sim` debugging
              --to <x,y,z>        Goal position for single-query `sim` debugging
              --ground            Single-query `sim`: run the ground (mesh) pathfind instead of flight
              --verbose, -v       Print per-query diagnostic details
              -h, --help          Show this help
            """);
    }

    /// <summary>
    /// Resolves configured dump paths (or auto-discovers standard XIVLauncher / multi-profile locations)
    /// into a deduplicated, sorted list of dump JSON file paths.
    /// </summary>
    public List<string> DiscoverDumpFiles()
    {
        var roots = new List<string>();
        if (DumpPaths.Count > 0)
        {
            roots.AddRange(DumpPaths);
        }
        else
        {
            AddGlobSubdirs(@"D:\Games\FFXIV_Settings", @"XIVLauncher\pluginConfigs\vnavmesh\dumps", roots);

            var appData = Environment.GetFolderPath(Environment.SpecialFolder.ApplicationData);
            if (!string.IsNullOrEmpty(appData))
            {
                var p = Path.Combine(appData, "XIVLauncher", "pluginConfigs", "vnavmesh", "dumps");
                if (Directory.Exists(p))
                    roots.Add(p);
            }
        }

        var files = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        foreach (var root in roots)
        {
            if (File.Exists(root))
            {
                if (root.EndsWith(".json", StringComparison.OrdinalIgnoreCase))
                    files.Add(Path.GetFullPath(root));
                continue;
            }

            if (!Directory.Exists(root))
                continue;

            try
            {
                foreach (var f in Directory.EnumerateFiles(root, "*.json", SearchOption.AllDirectories))
                {
                    var name = Path.GetFileName(f);
                    if (name.StartsWith("vnav_dump_", StringComparison.OrdinalIgnoreCase)
                        || name.StartsWith("auto_", StringComparison.OrdinalIgnoreCase)
                        || DumpPaths.Count > 0)
                    {
                        files.Add(Path.GetFullPath(f));
                    }
                }
            }
            catch (Exception ex)
            {
                Console.Error.WriteLine($"[warn] Failed scanning dump dir '{root}': {ex.Message}");
            }
        }

        return files.OrderBy(f => f, StringComparer.OrdinalIgnoreCase).ToList();
    }

    /// <summary>
    /// Returns mesh cache directories ordered by descending priority:
    /// 1. Explicit --meshes dirs (in CLI order)
    /// 2. %LOCALAPPDATA%\vnavmesh\meshcache
    /// 3. %APPDATA%\XIVLauncher\pluginConfigs\vnavmesh\meshcache
    /// 4. D:\Games\FFXIV_Settings\*\XIVLauncher\pluginConfigs\vnavmesh\meshcache
    /// </summary>
    public List<(string Dir, int Priority)> DiscoverMeshDirs()
    {
        var result = new List<(string Dir, int Priority)>();
        var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);

        void TryAdd(string dir, int priority)
        {
            if (string.IsNullOrWhiteSpace(dir) || !Directory.Exists(dir))
                return;
            var full = Path.GetFullPath(dir);
            if (seen.Add(full))
                result.Add((full, priority));
        }

        foreach (var explicitDir in MeshDirs)
            TryAdd(explicitDir, 0);

        var localAppData = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
        if (!string.IsNullOrEmpty(localAppData))
            TryAdd(Path.Combine(localAppData, "vnavmesh", "meshcache"), 1);

        var appData = Environment.GetFolderPath(Environment.SpecialFolder.ApplicationData);
        if (!string.IsNullOrEmpty(appData))
            TryAdd(Path.Combine(appData, "XIVLauncher", "pluginConfigs", "vnavmesh", "meshcache"), 2);

        var multiDirs = new List<string>();
        AddGlobSubdirs(@"D:\Games\FFXIV_Settings", @"XIVLauncher\pluginConfigs\vnavmesh\meshcache", multiDirs);
        foreach (var d in multiDirs)
            TryAdd(d, 3);

        return result;
    }

    private static void AddGlobSubdirs(string baseDir, string relativeSubdir, List<string> target)
    {
        if (!Directory.Exists(baseDir))
            return;

        try
        {
            foreach (var profileDir in Directory.EnumerateDirectories(baseDir))
            {
                var candidate = Path.Combine(profileDir, relativeSubdir);
                if (Directory.Exists(candidate))
                    target.Add(candidate);
            }
        }
        catch (Exception ex)
        {
            Console.Error.WriteLine($"[warn] Failed scanning '{baseDir}': {ex.Message}");
        }
    }
}
