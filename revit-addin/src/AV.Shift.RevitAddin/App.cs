using System;
using System.Collections.Generic;
using System.IO;
using System.Reflection;
using Autodesk.Revit.UI;
using AV.Shift.RevitAddin.Commands;

namespace AV.Shift.RevitAddin
{
    /// <summary>
    /// Native Revit 2024 to current (2024/2025/2026/2027+) application entry point for AV Shift.
    /// Shares the single "AV Tools" ribbon tab with NX Xplode and AV Snap.
    /// Creates "AV Tools" only if not already present. No pyRevit required.
    /// </summary>
    public sealed class App : IExternalApplication
    {
        public const string SharedRibbonTabName = "AV Tools";
        public const string ShiftPanelName = "AV Shift";

        public Result OnStartup(UIControlledApplication application)
        {
            try
            {
                application.CreateRibbonTab(SharedRibbonTabName);
            }
            catch
            {
                // Tab already exists; seamlessly share it without creating a duplicate tab.
            }

            RibbonPanel? panel = null;
            try
            {
                List<RibbonPanel> panels = application.GetRibbonPanels(SharedRibbonTabName);
                if (panels != null)
                {
                    foreach (RibbonPanel existing in panels)
                    {
                        if (string.Equals(existing.Name, ShiftPanelName, StringComparison.OrdinalIgnoreCase))
                        {
                            panel = existing;
                            break;
                        }
                    }
                }
            }
            catch
            {
                // Safe fallback across Revit API versions
            }

            panel ??= application.CreateRibbonPanel(SharedRibbonTabName, ShiftPanelName);

            string assemblyPath = Assembly.GetExecutingAssembly().Location;

            AddButtonIfMissing(
                panel,
                new PushButtonData(
                    "btn_AVShift_AutoBuild",
                    "AV Shift",
                    assemblyPath,
                    typeof(CommandAutoBuildFromScan).FullName!)
                {
                    ToolTip = "Run AV Shift Scan-to-BIM on a point cloud (+ optional NavVis .bundle) and build native Revit Levels, Walls, Doors, and Windows.",
                    LongDescription = "Select a point cloud (.e57, .las, .laz, .ply, .npz) and optional NavVis .bundle archive to run the AV Shift Scan-to-BIM engine and generate native Revit geometry directly in the active document (no pyRevit required)."
                });

            AddButtonIfMissing(
                panel,
                new PushButtonData(
                    "btn_AVShift_LearnFromRvt",
                    "Learn from\nFinal RVT",
                    assemblyPath,
                    typeof(CommandLearnFromRvt).FullName!)
                {
                    ToolTip = "Extract finished Wall, Door, and Window dimensions from the active Revit document into the AV Shift learned priors corpus.",
                    LongDescription = "Captures finished architectural dimensions from the active Revit model and merges them into data/learned_priors_corpus.json so future Scan-to-BIM runs continuously improve."
                });

            return Result.Succeeded;
        }

        public Result OnShutdown(UIControlledApplication application)
        {
            return Result.Succeeded;
        }

        private static void AddButtonIfMissing(RibbonPanel panel, PushButtonData data)
        {
            try
            {
                foreach (RibbonItem item in panel.GetItems())
                {
                    if (string.Equals(item.Name, data.Name, StringComparison.OrdinalIgnoreCase))
                    {
                        return;
                    }
                }
                panel.AddItem(data);
            }
            catch
            {
                // Ignore duplicate registration on reload
            }
        }
    }
}
