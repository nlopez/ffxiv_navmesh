using System;
using System.Collections.Generic;
using System.IO;
using System.Text.Json;

namespace vnavmesh.Sim;

public static class Program
{
    public static int Main(string[] args)
    {
        SimOptions opts;
        try
        {
            opts = SimOptions.Parse(args);
        }
        catch (Exception ex)
        {
            Console.Error.WriteLine($"Error: {ex.Message}");
            SimOptions.PrintHelp();
            return 2;
        }

        if (opts.ShowHelp)
        {
            SimOptions.PrintHelp();
            return 0;
        }

        var meshDirs = opts.DiscoverMeshDirs();
        var loader = new MeshLoader(meshDirs, opts.KeepCacheCount);
        var reportObj = new Dictionary<string, object?>();
        int exitCode = 0;

        switch (opts.Command)
        {
            case "replay":
                reportObj["replay"] = DumpReplayRunner.Run(opts, loader);
                break;

            case "audit":
                reportObj["audit"] = ZoneAuditRunner.Run(opts, loader);
                break;

            case "fuzz":
                reportObj["fuzz"] = FuzzRunner.Run(opts, loader);
                break;

            case "sim":
                reportObj["sim"] = KinematicSimRunner.RunCli(opts, loader);
                break;

            case "arrival":
                var arrival = ArrivalScenarioRunner.Run(opts, loader);
                reportObj["arrival"] = arrival;
                if (arrival.Failed > 0)
                    exitCode = 1;
                break;

            case "all":
                reportObj["replay"] = DumpReplayRunner.Run(opts, loader);
                reportObj["audit"] = ZoneAuditRunner.Run(opts, loader);
                reportObj["fuzz"] = FuzzRunner.Run(opts, loader);
                break;
        }

        if (!string.IsNullOrWhiteSpace(opts.ReportPath))
        {
            var fullReportPath = Path.GetFullPath(opts.ReportPath);
            var parent = Path.GetDirectoryName(fullReportPath);
            if (!string.IsNullOrEmpty(parent))
                Directory.CreateDirectory(parent);

            var json = JsonSerializer.Serialize(reportObj, new JsonSerializerOptions { WriteIndented = true });
            File.WriteAllText(fullReportPath, json);
            Console.WriteLine($"[report] Wrote JSON report to {fullReportPath}");
        }

        return exitCode;
    }
}
