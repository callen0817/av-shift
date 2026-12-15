using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Text.RegularExpressions;
using Autodesk.Revit.Attributes;
using Autodesk.Revit.DB;
using Autodesk.Revit.DB.PointClouds;
using Autodesk.Revit.DB.Structure;
using Autodesk.Revit.UI;
using Microsoft.Win32;

namespace AV.Shift.RevitAddin.Commands
{
    internal static class ShiftHelpers
    {
        public const double MetersToFeet = 1.0 / 0.3048;
        public const double FeetToMeters = 0.3048;

        public static string? FindRepoRoot()
        {
            foreach (string envKey in new[] { "AV_SHIFT_ROOT", "REISOURCE_SCAN2BIM_ROOT" })
            {
                string? val = Environment.GetEnvironmentVariable(envKey);
                if (!string.IsNullOrWhiteSpace(val) && File.Exists(Path.Combine(val, "scripts", "process_scan_bundle.py")))
                {
                    return val;
                }
            }

            string? asmDir = Path.GetDirectoryName(typeof(ShiftHelpers).Assembly.Location);
            if (!string.IsNullOrEmpty(asmDir))
            {
                // Bundled engine installed alongside net48 / net8.0-windows / net10.0-windows
                string parentDir = Path.GetDirectoryName(asmDir) ?? asmDir;
                foreach (string candidate in new[] { Path.Combine(parentDir, "engine"), Path.Combine(asmDir, "engine") })
                {
                    if (File.Exists(Path.Combine(candidate, "scripts", "process_scan_bundle.py")))
                    {
                        return candidate;
                    }
                }
            }

            string? cur = asmDir;
            for (int i = 0; i < 8 && !string.IsNullOrEmpty(cur); i++)
            {
                if (File.Exists(Path.Combine(cur, "scripts", "process_scan_bundle.py")))
                {
                    return cur;
                }
                cur = Path.GetDirectoryName(cur);
            }

            return null;
        }

        public static string ResolvePythonExe(string repoRoot)
        {
            string? envPy = Environment.GetEnvironmentVariable("AV_SHIFT_PYTHON");
            if (!string.IsNullOrWhiteSpace(envPy) && File.Exists(envPy)) return envPy;

            string venvPy = Path.Combine(repoRoot, ".venv", "Scripts", "python.exe");
            if (File.Exists(venvPy)) return venvPy;

            string? shiftRoot = Environment.GetEnvironmentVariable("AV_SHIFT_ROOT");
            if (!string.IsNullOrWhiteSpace(shiftRoot))
            {
                string rootVenv = Path.Combine(shiftRoot, ".venv", "Scripts", "python.exe");
                if (File.Exists(rootVenv)) return rootVenv;
            }

            return "python";
        }

        public static (int ExitCode, string Output) RunProcess(string fileName, string arguments, string workingDirectory)
        {
            var psi = new ProcessStartInfo
            {
                FileName = fileName,
                Arguments = arguments,
                WorkingDirectory = workingDirectory,
                UseShellExecute = false,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                CreateNoWindow = true,
            };
            using var proc = Process.Start(psi)!;
            string stdout = proc.StandardOutput.ReadToEnd();
            string stderr = proc.StandardError.ReadToEnd();
            proc.WaitForExit();
            return (proc.ExitCode, (stdout + "\n" + stderr).Trim());
        }

        public static double GetParamMeters(Element? elem, BuiltInParameter bip, double fallback)
        {
            if (elem == null) return fallback;
            try
            {
                Parameter? p = elem.get_Parameter(bip);
                if (p != null && p.HasValue)
                {
                    return Math.Round(p.AsDouble() * FeetToMeters, 4);
                }
            }
            catch
            {
                // Ignore missing parameters across families
            }
            return fallback;
        }

        public static int ExtractRevitPointCloudsToPly(IList<PointCloudInstance> clouds, string outPlyPath)
        {
            var xyzList = new List<float>(300_000);
            int maxPerCloud = Math.Max(100_000, 950_000 / Math.Max(1, clouds.Count));

            foreach (PointCloudInstance pc in clouds)
            {
                BoundingBoxXYZ? bb = pc.get_BoundingBox(null);
                double minX = (bb != null ? bb.Min.X : -5000.0) - 5.0;
                double minY = (bb != null ? bb.Min.Y : -5000.0) - 5.0;
                double minZ = (bb != null ? bb.Min.Z : -5000.0) - 5.0;
                double maxX = (bb != null ? bb.Max.X : 5000.0) + 5.0;
                double maxY = (bb != null ? bb.Max.Y : 5000.0) + 5.0;
                double maxZ = (bb != null ? bb.Max.Z : 5000.0) + 5.0;

                var planes = new List<Plane>
                {
                    Plane.CreateByNormalAndOrigin(XYZ.BasisX, new XYZ(minX, 0.0, 0.0)),
                    Plane.CreateByNormalAndOrigin(-XYZ.BasisX, new XYZ(maxX, 0.0, 0.0)),
                    Plane.CreateByNormalAndOrigin(XYZ.BasisY, new XYZ(0.0, minY, 0.0)),
                    Plane.CreateByNormalAndOrigin(-XYZ.BasisY, new XYZ(0.0, maxY, 0.0)),
                    Plane.CreateByNormalAndOrigin(XYZ.BasisZ, new XYZ(0.0, 0.0, minZ)),
                    Plane.CreateByNormalAndOrigin(-XYZ.BasisZ, new XYZ(0.0, 0.0, maxZ)),
                };
                PointCloudFilter filter = PointCloudFilterFactory.CreateMultiPlaneFilter(planes);

                Transform tr = pc.GetTransform();
                PointCollection pts = pc.GetPoints(filter, 0.05, maxPerCloud);
                foreach (CloudPoint cp in pts)
                {
                    XYZ w = tr.OfPoint(new XYZ(cp.X, cp.Y, cp.Z));
                    xyzList.Add((float)(w.X * FeetToMeters));
                    xyzList.Add((float)(w.Y * FeetToMeters));
                    xyzList.Add((float)(w.Z * FeetToMeters));
                }
            }

            int count = xyzList.Count / 3;
            if (count == 0) return 0;

            using var fs = new FileStream(outPlyPath, FileMode.Create, FileAccess.Write, FileShare.None);
            using var bw = new BinaryWriter(fs);
            string header =
                "ply\n" +
                "format binary_little_endian 1.0\n" +
                $"element vertex {count}\n" +
                "property float x\n" +
                "property float y\n" +
                "property float z\n" +
                "end_header\n";
            bw.Write(System.Text.Encoding.ASCII.GetBytes(header));
            for (int i = 0; i < xyzList.Count; i++)
            {
                bw.Write(xyzList[i]);
            }
            return count;
        }
    }

    [Transaction(TransactionMode.Manual)]
    public sealed class CommandAutoBuildFromScan : IExternalCommand
    {
        public Result Execute(ExternalCommandData commandData, ref string message, ElementSet elements)
        {
            UIDocument? uidoc = commandData.Application.ActiveUIDocument;
            if (uidoc == null || uidoc.Document == null)
            {
                TaskDialog.Show("AV Shift", "Please open a Revit project document first.");
                return Result.Cancelled;
            }
            Document doc = uidoc.Document;

            string? repoRoot = ShiftHelpers.FindRepoRoot();
            if (string.IsNullOrEmpty(repoRoot))
            {
                TaskDialog.Show(
                    "AV Shift",
                    "Could not locate the AV Shift Python engine.\nSet the AV_SHIFT_ROOT environment variable to your av-shift folder.");
                return Result.Failed;
            }

            string outDir = Path.Combine(Path.GetTempPath(), "av_shift_s2b_" + Guid.NewGuid().ToString("N").Substring(0, 8));
            Directory.CreateDirectory(outDir);

            // Check if the user has selected PointCloudInstances or if any exist in the active model
            var selectedClouds = uidoc.Selection.GetElementIds()
                .Select(id => doc.GetElement(id))
                .OfType<PointCloudInstance>()
                .ToList();
            var allModelClouds = new FilteredElementCollector(doc)
                .OfClass(typeof(PointCloudInstance))
                .Cast<PointCloudInstance>()
                .ToList();

            string? cloudPath = null;
            if (allModelClouds.Count > 0)
            {
                var targetClouds = selectedClouds.Count > 0 ? selectedClouds : allModelClouds;
                string names = string.Join(", ", targetClouds.Select(c => c.Name).Take(3));
                if (targetClouds.Count > 3) names += $" (+{targetClouds.Count - 3} more)";

                var srcDlg = new TaskDialog("AV Shift — Select Point Cloud Source")
                {
                    MainInstruction = selectedClouds.Count > 0
                        ? $"Use {selectedClouds.Count} selected point cloud(s) in this model?"
                        : $"Found {allModelClouds.Count} point cloud(s) linked in this model.",
                    MainContent = $"Model point cloud(s): {names}",
                    CommonButtons = TaskDialogCommonButtons.Cancel,
                };
                srcDlg.AddCommandLink(
                    TaskDialogCommandLinkId.CommandLink1,
                    selectedClouds.Count > 0
                        ? $"Use Selected Model Point Cloud(s) ({selectedClouds.Count})"
                        : $"Use Point Cloud(s) in Active Model ({allModelClouds.Count})",
                    "Extracts 3D points directly from the linked .rcp/.rcs point cloud(s) in Revit coordinates — no file browser needed.");
                srcDlg.AddCommandLink(
                    TaskDialogCommandLinkId.CommandLink2,
                    "Browse for Point Cloud File on Disk...",
                    "Select an external .e57, .las, .laz, .ply, or .npz file.");

                TaskDialogResult choice = srcDlg.Show();
                if (choice == TaskDialogResult.Cancel) return Result.Cancelled;

                if (choice == TaskDialogResult.CommandLink1)
                {
                    string plyPath = Path.Combine(outDir, "revit_model_cloud.ply");
                    int ptCount = ShiftHelpers.ExtractRevitPointCloudsToPly(targetClouds, plyPath);
                    if (ptCount == 0)
                    {
                        TaskDialog.Show("AV Shift", "No points could be read from the linked Revit point cloud(s).");
                        return Result.Failed;
                    }
                    cloudPath = plyPath;
                }
            }

            if (string.IsNullOrEmpty(cloudPath))
            {
                var cloudDlg = new OpenFileDialog
                {
                    Title = "AV Shift — Select Point Cloud for Auto-Build",
                    Filter = "Point Clouds (*.e57;*.las;*.laz;*.ply;*.npz)|*.e57;*.las;*.laz;*.ply;*.npz|All Files (*.*)|*.*",
                };
                if (cloudDlg.ShowDialog() != true)
                {
                    return Result.Cancelled;
                }
                cloudPath = cloudDlg.FileName;
            }

            string? bundlePath = null;
            TaskDialogResult useBundle = TaskDialog.Show(
                "AV Shift",
                "Do you also have a NavVis .bundle archive for Panorama Vision + 24-bit Depth Fusion?",
                TaskDialogCommonButtons.Yes | TaskDialogCommonButtons.No);
            if (useBundle == TaskDialogResult.Yes)
            {
                var bundleDlg = new OpenFileDialog
                {
                    Title = "AV Shift — Select NavVis .bundle Archive (Optional)",
                    Filter = "NavVis Bundles (*.bundle;*.zip)|*.bundle;*.zip|All Files (*.*)|*.*",
                };
                if (bundleDlg.ShowDialog() == true)
                {
                    bundlePath = bundleDlg.FileName;
                }
            }

            string pythonExe = ShiftHelpers.ResolvePythonExe(repoRoot!);
            string scriptPath = Path.Combine(repoRoot!, "scripts", "process_scan_bundle.py");
            string projSlug = Regex.Replace(doc.Title ?? "AVShift_Project", @"[^a-zA-Z0-9_]+", "_").Trim('_');
            if (string.IsNullOrEmpty(projSlug)) projSlug = "AVShift_Project";
            string args = $"\"{scriptPath}\" --e57 \"{cloudPath}\" --out-dir \"{outDir}\" --project \"{projSlug}\"";
            if (!string.IsNullOrEmpty(bundlePath))
            {
                args += $" --bundle \"{bundlePath}\"";
            }

            var (exitCode, procOut) = ShiftHelpers.RunProcess(pythonExe, args, repoRoot!);
            if (exitCode != 0)
            {
                TaskDialog.Show("AV Shift Error", $"Scan-to-BIM extraction failed (exit {exitCode}):\n\n{procOut}");
                return Result.Failed;
            }

            string? manifestPath = Directory.GetFiles(outDir, "*_bim_manifest.json").FirstOrDefault();
            if (string.IsNullOrEmpty(manifestPath))
            {
                TaskDialog.Show("AV Shift", $"Extraction completed, but no *_bim_manifest.json was found in:\n{outDir}");
                return Result.Failed;
            }

            int createdLevels = 0, createdWalls = 0, createdDoors = 0, createdWindows = 0;
            using (JsonDocument jdoc = JsonDocument.Parse(File.ReadAllText(manifestPath)))
            using (var tx = new Transaction(doc, "AV Shift — Auto-Build from Scan"))
            {
                tx.Start();
                JsonElement root = jdoc.RootElement;

                var levelMap = new Dictionary<string, Level>(StringComparer.OrdinalIgnoreCase);
                foreach (Level existing in new FilteredElementCollector(doc).OfClass(typeof(Level)).Cast<Level>())
                {
                    levelMap[existing.Name] = existing;
                }

                if (root.TryGetProperty("levels", out JsonElement levelsEl) && levelsEl.ValueKind == JsonValueKind.Array)
                {
                    foreach (JsonElement lv in levelsEl.EnumerateArray())
                    {
                        string name = lv.TryGetProperty("name", out var nEl) ? (nEl.GetString() ?? "Level") : "Level";
                        double elevM = lv.TryGetProperty("elevation_m", out var eEl) ? eEl.GetDouble() : 0.0;
                        if (!levelMap.ContainsKey(name))
                        {
                            Level created = Level.Create(doc, elevM * ShiftHelpers.MetersToFeet);
                            try { created.Name = name; } catch { }
                            levelMap[name] = created;
                            createdLevels++;
                        }
                    }
                }

                Level defaultLevel = levelMap.Values.OrderBy(l => l.Elevation).First();
                WallType? defaultWallType = new FilteredElementCollector(doc)
                    .OfClass(typeof(WallType))
                    .Cast<WallType>()
                    .FirstOrDefault(wt => wt.Kind == WallKind.Basic);

                FamilySymbol? doorSymbol = new FilteredElementCollector(doc)
                    .OfCategory(BuiltInCategory.OST_Doors)
                    .OfClass(typeof(FamilySymbol))
                    .Cast<FamilySymbol>()
                    .FirstOrDefault();
                FamilySymbol? windowSymbol = new FilteredElementCollector(doc)
                    .OfCategory(BuiltInCategory.OST_Windows)
                    .OfClass(typeof(FamilySymbol))
                    .Cast<FamilySymbol>()
                    .FirstOrDefault();

                var wallById = new Dictionary<string, Wall>(StringComparer.OrdinalIgnoreCase);

                if (defaultWallType != null && root.TryGetProperty("walls", out JsonElement wallsEl) && wallsEl.ValueKind == JsonValueKind.Array)
                {
                    foreach (JsonElement w in wallsEl.EnumerateArray())
                    {
                        if (!w.TryGetProperty("start", out var sEl) || !w.TryGetProperty("end", out var eEl)) continue;
                        double sx = sEl[0].GetDouble() * ShiftHelpers.MetersToFeet;
                        double sy = sEl[1].GetDouble() * ShiftHelpers.MetersToFeet;
                        double ex = eEl[0].GetDouble() * ShiftHelpers.MetersToFeet;
                        double ey = eEl[1].GetDouble() * ShiftHelpers.MetersToFeet;
                        double baseZ = (w.TryGetProperty("base_z", out var bzEl) ? bzEl.GetDouble() : 0.0) * ShiftHelpers.MetersToFeet;
                        double heightFt = (w.TryGetProperty("height", out var hEl) ? hEl.GetDouble() : 2.7) * ShiftHelpers.MetersToFeet;

                        var p0 = new XYZ(sx, sy, baseZ);
                        var p1 = new XYZ(ex, ey, baseZ);
                        if (p0.DistanceTo(p1) < 0.05) continue;

                        Level hostLevel = levelMap.Values.OrderBy(l => Math.Abs(l.Elevation - baseZ)).FirstOrDefault() ?? defaultLevel;
                        Wall wall = Wall.Create(doc, Line.CreateBound(p0, p1), defaultWallType.Id, hostLevel.Id, Math.Max(0.5, heightFt), baseZ - hostLevel.Elevation, false, false);
                        createdWalls++;
                        if (w.TryGetProperty("id", out var idEl) && idEl.GetString() is string wid)
                        {
                            wallById[wid] = wall;
                        }
                    }
                }

                void PlaceOpenings(string propName, FamilySymbol? sym, ref int counter)
                {
                    if (sym == null || !root.TryGetProperty(propName, out JsonElement arr) || arr.ValueKind != JsonValueKind.Array) return;
                    if (!sym.IsActive) sym.Activate();
                    foreach (JsonElement op in arr.EnumerateArray())
                    {
                        if (!op.TryGetProperty("position", out var posEl)) continue;
                        double px = posEl[0].GetDouble() * ShiftHelpers.MetersToFeet;
                        double py = posEl[1].GetDouble() * ShiftHelpers.MetersToFeet;
                        double pz = (posEl.GetArrayLength() >= 3 ? posEl[2].GetDouble() : 0.0) * ShiftHelpers.MetersToFeet;
                        var pt = new XYZ(px, py, pz);
                        Wall? host = null;
                        if (op.TryGetProperty("host_wall_id", out var hwEl) && hwEl.GetString() is string hwid && wallById.TryGetValue(hwid, out var found))
                        {
                            host = found;
                        }
                        if (host != null)
                        {
                            Level hostLevel = doc.GetElement(host.LevelId) as Level ?? defaultLevel;
                            doc.Create.NewFamilyInstance(pt, sym, host, hostLevel, StructuralType.NonStructural);
                            counter++;
                        }
                    }
                }

                PlaceOpenings("doors", doorSymbol, ref createdDoors);
                PlaceOpenings("windows", windowSymbol, ref createdWindows);

                tx.Commit();
            }

            TaskDialog.Show(
                "AV Shift — Complete",
                $"Built native Revit elements from scan:\n\n" +
                $"• Levels: {createdLevels}\n" +
                $"• Walls: {createdWalls}\n" +
                $"• Doors: {createdDoors}\n" +
                $"• Windows: {createdWindows}\n\n" +
                $"Full manifest & IFC4 output saved in:\n{outDir}");
            return Result.Succeeded;
        }
    }

    [Transaction(TransactionMode.ReadOnly)]
    public sealed class CommandLearnFromRvt : IExternalCommand
    {
        public Result Execute(ExternalCommandData commandData, ref string message, ElementSet elements)
        {
            UIDocument? uidoc = commandData.Application.ActiveUIDocument;
            if (uidoc == null || uidoc.Document == null)
            {
                TaskDialog.Show("AV Shift", "Please open a finished Revit model first.");
                return Result.Cancelled;
            }
            Document doc = uidoc.Document;

            string? repoRoot = ShiftHelpers.FindRepoRoot();
            if (string.IsNullOrEmpty(repoRoot))
            {
                TaskDialog.Show(
                    "AV Shift",
                    "Could not locate the AV Shift Python engine.\nSet the AV_SHIFT_ROOT environment variable to your av-shift folder.");
                return Result.Failed;
            }

            string slug = Regex.Replace(doc.Title ?? "ActiveRevitProject", @"[^a-zA-Z0-9_]+", "_").Trim('_');
            if (string.IsNullOrEmpty(slug)) slug = "project";

            var levels = new FilteredElementCollector(doc)
                .OfCategory(BuiltInCategory.OST_Levels)
                .WhereElementIsNotElementType()
                .Cast<Level>()
                .Select(l => new { name = l.Name, elevation_m = Math.Round(l.Elevation * ShiftHelpers.FeetToMeters, 4) })
                .ToList();

            var walls = new List<object>();
            foreach (Wall w in new FilteredElementCollector(doc).OfCategory(BuiltInCategory.OST_Walls).WhereElementIsNotElementType().Cast<Wall>())
            {
                if (w.Location is not LocationCurve lc || lc.Curve == null) continue;
                XYZ p0 = lc.Curve.GetEndPoint(0);
                XYZ p1 = lc.Curve.GetEndPoint(1);
                walls.Add(new
                {
                    id = w.Id.ToString(),
                    start = new[] { Math.Round(p0.X * ShiftHelpers.FeetToMeters, 4), Math.Round(p0.Y * ShiftHelpers.FeetToMeters, 4) },
                    end = new[] { Math.Round(p1.X * ShiftHelpers.FeetToMeters, 4), Math.Round(p1.Y * ShiftHelpers.FeetToMeters, 4) },
                    base_z = Math.Round(p0.Z * ShiftHelpers.FeetToMeters, 4),
                    thickness = Math.Round(w.Width * ShiftHelpers.FeetToMeters, 4),
                    height = ShiftHelpers.GetParamMeters(w, BuiltInParameter.WALL_USER_HEIGHT_PARAM, 2.7),
                });
            }

            List<object> CollectOpenings(BuiltInCategory bic)
            {
                var list = new List<object>();
                foreach (FamilyInstance fi in new FilteredElementCollector(doc).OfCategory(bic).WhereElementIsNotElementType().OfClass(typeof(FamilyInstance)).Cast<FamilyInstance>())
                {
                    if (fi.Location is not LocationPoint lp || lp.Point == null) continue;
                    XYZ pt = lp.Point;
                    double wm = ShiftHelpers.GetParamMeters(fi.Symbol, BuiltInParameter.DOOR_WIDTH, 0.0);
                    if (wm <= 0.01) wm = ShiftHelpers.GetParamMeters(fi.Symbol, BuiltInParameter.WINDOW_WIDTH, 0.91);
                    double hm = ShiftHelpers.GetParamMeters(fi.Symbol, BuiltInParameter.DOOR_HEIGHT, 0.0);
                    if (hm <= 0.01) hm = ShiftHelpers.GetParamMeters(fi.Symbol, BuiltInParameter.WINDOW_HEIGHT, 2.13);
                    list.Add(new
                    {
                        position = new[] { Math.Round(pt.X * ShiftHelpers.FeetToMeters, 4), Math.Round(pt.Y * ShiftHelpers.FeetToMeters, 4), Math.Round(pt.Z * ShiftHelpers.FeetToMeters, 4) },
                        width = wm,
                        height = hm,
                    });
                }
                return list;
            }

            var doors = CollectOpenings(BuiltInCategory.OST_Doors);
            var windows = CollectOpenings(BuiltInCategory.OST_Windows);

            var payload = new
            {
                project = slug,
                source = "av_shift_native_addin",
                levels,
                walls,
                doors,
                windows,
            };

            string tmpDir = Path.Combine(Path.GetTempPath(), "av_shift_learn_" + Guid.NewGuid().ToString("N").Substring(0, 8));
            Directory.CreateDirectory(tmpDir);
            string gtPath = Path.Combine(tmpDir, $"{slug}_rvt_gt.json");
            File.WriteAllText(gtPath, JsonSerializer.Serialize(payload, new JsonSerializerOptions { WriteIndented = true }));

            string pythonExe = ShiftHelpers.ResolvePythonExe(repoRoot!);
            string priorsPath = Path.Combine(repoRoot!, "data", "learned_priors_corpus.json");
            string scriptPath = Path.Combine(repoRoot!, "scripts", "ingest_ifc_priors.py");
            var (exitCode, procOut) = ShiftHelpers.RunProcess(
                pythonExe,
                $"\"{scriptPath}\" --rvt-gt \"{gtPath}\" --out \"{priorsPath}\" --merge-existing",
                repoRoot!);

            if (exitCode == 0)
            {
                TaskDialog.Show(
                    "AV Shift — Learned!",
                    $"Successfully learned from '{doc.Title}'!\n\n" +
                    $"• Walls: {walls.Count}\n" +
                    $"• Doors: {doors.Count}\n" +
                    $"• Windows: {windows.Count}\n\n" +
                    $"Merged into: {priorsPath}");
                return Result.Succeeded;
            }

            TaskDialog.Show("AV Shift Error", $"Failed to merge priors (exit {exitCode}):\n\n{procOut}");
            return Result.Failed;
        }
    }
}
