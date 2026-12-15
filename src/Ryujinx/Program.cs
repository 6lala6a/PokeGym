using Avalonia;
using Avalonia.Threading;
using DiscordRPC;
using Gommon;
using Projektanker.Icons.Avalonia;
using Projektanker.Icons.Avalonia.FontAwesome;
using Projektanker.Icons.Avalonia.MaterialDesign;
using Ryujinx.Ava.Systems;
using Ryujinx.Ava.Systems.Configuration;
using Ryujinx.Ava.Systems.Configuration.System;
using Ryujinx.Ava.UI.Helpers;
using Ryujinx.Ava.UI.Windows;
using Ryujinx.Ava.Utilities;
using Ryujinx.Ava.Utilities.SystemInfo;
using Ryujinx.Common;
using Ryujinx.Common.Configuration;
using Ryujinx.Common.GraphicsDriver;
using Ryujinx.Common.Logging;
using Ryujinx.Common.SystemInterop;
using Ryujinx.Graphics.Vulkan.MoltenVK;
using Ryujinx.Headless;
using Ryujinx.SDL2.Common;
using System;
using System.Collections.Generic;
using System.IO;
using System.Runtime.InteropServices;
using System.Security.Principal;
using System.Threading.Tasks;
using System.Threading;
using Ryujinx.Input.SDL2; 
using Ryujinx.Input;
using System.Text.Json;
using System.Net.Http;
using System.Text;
using System.Linq; 
using System.Diagnostics;
using System.Drawing;
using System.Drawing.Imaging;
using System.Text.RegularExpressions;
using System.Text.Json.Nodes;
using SkiaSharp;

namespace Ryujinx.Ava
{
    public class AgentActionDef
    {
        public string type { get; set; }
        public int duration { get; set; }
        public List<float> parameters { get; set; } // Button actions may omit parameters.
    }

    // Task-specific descriptions.
    public class TaskCatalog
    {
        public List<TaskDefinition> Tasks { get; set; } = new();
    }

    public class TaskDefinition
    {
        public int Id { get; set; }
        public string FolderName { get; set; }
        public string Description { get; set; }
        public int MaxActions { get; set; }
        public List<TaskSuccessCondition> SuccessAny { get; set; } = new();
    }

    public class TaskSuccessCondition
    {
        public string Type { get; set; }
        public string Value { get; set; }
        public string Field { get; set; }
        public int? IntValue { get; set; }
        public float? XMin { get; set; }
        public float? XMax { get; set; }
        public float? ZMin { get; set; }
        public float? ZMax { get; set; }
    }

    // Model response data structure.
    public class ModelResponse
    {
        public string reasoning { get; set; }
        public JsonElement actions { get; set; }
    }

    // Recorded agent history entry.
    public class HistoryEntry
    {
        public int ID { get; set; }
        public string RawResponse { get; set; }
        public string reasoning { get; set; }
        public JsonElement actions { get; set; }
        public string Map { get; set; }
        public float X { get; set; }
        public float Y { get; set; }
        public float Z { get; set; }
        public int Q1 { get; set; }
        public int Q2 { get; set; }
        public int Q3 { get; set; }
        public int invalidActionCount { get; set; }
        public bool HasMovement { get; set; }
        public int TaskSuccess { get; set; }
        public int InputTokens { get; set; }
        public int OutputTokens { get; set; }
    }

    internal static class Program
    {
        private static long _totalInputTokens = 0;
        private static long _totalOutputTokens = 0;

        // Frame history buffer.
        private static List<(byte[] data, int w, int h)> _frameHistory = new();
        private const int FrameBatchSize = 4;

        // Recorded model outputs.
        private static List<HistoryEntry> _modelOutputHistory = new();
        private static readonly object _historyLock = new();
        private static readonly Dictionary<string, Func<Task>> _macroRegistry = new(StringComparer.OrdinalIgnoreCase);
        private static readonly Dictionary<string, List<string>> _macroSteps = new(StringComparer.OrdinalIgnoreCase);

        // Visual enhancement configuration.
        public class VisualOp
        {
            public string Operation { get; set; }
            public Dictionary<string, object> Parameters { get; set; }
        }
        private static readonly Dictionary<string, List<VisualOp>> _visualEnhancements = new();

        // Cached configuration-selection scores.
        private static JsonDocument _baldScoresDoc;
        private static JsonElement _baldScoresRoot;
        private static string _baldScoresPath;

        public static double WindowScaleFactor { get; set; }
        public static double DesktopScaleFactor { get; set; } = 1.0;
        public static string Version { get; private set; }
        public static string ConfigurationPath { get; private set; }
        public static string GlobalConfigurationPath { get; private set; }
        public static bool UseExtraConfig { get; set; }
        public static bool PreviewerDetached { get; private set; }
        public static bool UseHardwareAcceleration { get; private set; }
        public static string BackendThreadingArg { get; private set; }

        private const uint MbIconwarning = 0x30;

        // Action constants.
        private const int MOVE_DURATION_MS = 500;
        private const int LOOK_DURATION_MS = 200;
        private const int BUTTON_DURATION_MS = 200;
        private const float STICK_MAX = 1.0f;
        private const float STICK_MIN = -1.0f;

        // Cached prompt text.
        private static string _promptAgent = "";
        private static string _currentTaskNameForSave = "UnknownTask";
        private static string _currentModelNameForSave = "UnknownModel";
        private static int _currentIteration = 0;
        private static int _currentEvolveConfigIndex = 1;
        public enum AgentRunMode
        {
            GraphEvo,
            ZeroShot,
            Iteration
        }

        public record RunConfig(
            bool IsLLMMode,
            bool PrintCoordinateLoop,
            bool IsAgentDefinedAction,
            AgentRunMode Mode,
            string ScoresPath,
            string OutputSuffix,
            string TaskCatalogPath,
            int Iteration
        );

        private static RunConfig BuildRunConfig()
        {
            string modeName = Environment.GetEnvironmentVariable("GRAPH_EVO_MODE") ?? "graphevo";
            AgentRunMode mode = modeName.ToLowerInvariant() switch
            {
                "graphevo" => AgentRunMode.GraphEvo,
                "zero-shot" => AgentRunMode.ZeroShot,
                "iteration" => AgentRunMode.Iteration,
                _ => throw new ArgumentException("GRAPH_EVO_MODE must be graphevo, zero-shot, or iteration.")
            };
            int iteration = 0;
            if (mode != AgentRunMode.ZeroShot)
            {
                string value = Environment.GetEnvironmentVariable("RYU_ITERATION");
                if (!int.TryParse(value, out iteration) || iteration < 1)
                    throw new ArgumentException("GraphEvo and iteration modes require RYU_ITERATION to be a positive integer.");
            }
            string defaultScoresPath = mode switch
            {
                AgentRunMode.GraphEvo => "method/results/graphevo_scores.json",
                AgentRunMode.Iteration => $"bald_scores_{iteration}_gpt6.json",
                _ => string.Empty,
            };
            string scoresPath = Environment.GetEnvironmentVariable("GRAPH_EVO_SCORES") ?? defaultScoresPath;
            string outputSuffix = Environment.GetEnvironmentVariable("GRAPH_EVO_OUTPUT_SUFFIX") ?? "graphevo";
            if (string.IsNullOrWhiteSpace(outputSuffix) || outputSuffix.IndexOfAny(Path.GetInvalidFileNameChars()) >= 0
                || outputSuffix.Contains('/') || outputSuffix.Contains('\\'))
                throw new ArgumentException("GRAPH_EVO_OUTPUT_SUFFIX must be a non-empty folder-name suffix.");

            return new RunConfig(
                IsLLMMode: true,
                PrintCoordinateLoop: true,
                IsAgentDefinedAction: false,
                Mode: mode,
                ScoresPath: scoresPath,
                OutputSuffix: outputSuffix,
                TaskCatalogPath: Environment.GetEnvironmentVariable("GRAPH_EVO_USE_EXAMPLE_TASKS") == "1"
                    ? "builtin:examples"
                    : Environment.GetEnvironmentVariable("GRAPH_EVO_TASK_CATALOG") ?? "configs/tasks.example.json",
                Iteration: iteration
            );
        }

        public static int Main(string[] args)
        {
            Version = ReleaseInformation.Version;

            // --- 1. Check the operating-system environment. ---
            if (OperatingSystem.IsWindows())
            {
                if (!OperatingSystem.IsWindowsVersionAtLeast(10, 0, 19041))
                {
                    _ = Win32NativeInterop.MessageBoxA(nint.Zero, "You are running an outdated version of Windows.\n\nRyujinx supports Windows 10 version 20H1 and newer.\n", $"Ryujinx {Version}", MbIconwarning);
                    return 0;
                }

                if (Environment.CurrentDirectory.StartsWithIgnoreCase("C:\\Program Files") ||
                    Environment.CurrentDirectory.StartsWithIgnoreCase("C:\\Program Files (x86)"))
                {
                    _ = Win32NativeInterop.MessageBoxA(nint.Zero, "Ryujinx is not intended to be run from the Program Files folder. Please move it out and relaunch.", $"Ryujinx {Version}", MbIconwarning);
                    return 0;
                }

                if (new WindowsPrincipal(WindowsIdentity.GetCurrent()).IsInRole(WindowsBuiltInRole.Administrator))
                {
                    _ = Win32NativeInterop.MessageBoxA(nint.Zero, "Ryujinx is not intended to be run as administrator.", $"Ryujinx {Version}", MbIconwarning);
                    return 0;
                }
            }
            PreviewerDetached = true;

            int commandLineTaskFlag = 1; // Default task ID.
            string envTaskId = Environment.GetEnvironmentVariable("RYU_TASK_ID");
            if (!string.IsNullOrEmpty(envTaskId) && int.TryParse(envTaskId, out int parsedId))
            {
                commandLineTaskFlag = parsedId;
                Console.WriteLine($"[System] Override Task Flag from Environment Variable: {commandLineTaskFlag}");
            }

            var config = BuildRunConfig();
            bool isLLMMode = config.IsLLMMode;
            bool PrintCoordinateLoop = config.PrintCoordinateLoop;
            bool isAgentDefinedAction = config.IsAgentDefinedAction;
            bool useGraphEvo = config.Mode == AgentRunMode.GraphEvo;
            int iteration = config.Iteration;
            string scoresPath = config.ScoresPath;
            _currentIteration = iteration;
            _baldScoresPath = scoresPath;
            Console.WriteLine($"[System] Agent mode: {config.Mode}, iteration: {iteration}");

            // Synchronize global control state.
            SDL2Keyboard.IsLLMMode = isLLMMode;
            Ryujinx.Graphics.Vulkan.Window.IsLLMMode = isLLMMode;

            if (isLLMMode)
            {
                Console.WriteLine("[System] LLM Control Mode Activated (Background Thread).");

                string apiKey = Environment.GetEnvironmentVariable("GRAPH_EVO_API_KEY") ?? string.Empty;
                string baseUrl = Environment.GetEnvironmentVariable("GRAPH_EVO_BASE_URL") ?? string.Empty;
                string modelName = Environment.GetEnvironmentVariable("GRAPH_EVO_MODEL") ?? "claude-sonnet-5-5";

                _currentModelNameForSave = useGraphEvo
                    ? $"{modelName}_{config.OutputSuffix}"
                    : modelName;

                _ = Task.Run(async () =>
                {
                    // Wait for the game to load.
                    Console.WriteLine("[Agent] Waiting 30s for game to load...");
                    await Task.Delay(30000);
                    await Action_PressA();
                    await Task.Delay(15000);

                    // Load the agent prompt.
                    try
                    {
                        string promptBasePath = Environment.GetEnvironmentVariable("GRAPH_EVO_PROMPT_DIR")
                            ?? Path.Combine(Environment.CurrentDirectory, "src", "Ryujinx");

                        _promptAgent = await File.ReadAllTextAsync(Path.Combine(promptBasePath, "Prompt.txt"));
                        Console.WriteLine("[System] Agent prompt loaded.");
                    }
                    catch (Exception ex)
                    {
                        Console.WriteLine($"[Fatal] Failed to load prompts: {ex.Message}");
                        // Set an exit code for the calling shell.
                        Environment.ExitCode = 1;
                        // Terminate the process immediately, bypassing cleanup hooks.
                        System.Diagnostics.Process.GetCurrentProcess().Kill(); 
                    }

                    // Scan state addresses.
                    var addresses = ScanAddresses();
                    IntPtr mapAddr = addresses.Item1;
                    IntPtr q1Addr = addresses.Item2;
                    IntPtr q2Addr = addresses.Item3;
                    IntPtr q3Addr = addresses.Item4;

                    // Print initial scan results once.
                    var initialState = EvalAction(mapAddr, q1Addr, q2Addr, q3Addr, "Unknown", 0, 0, 0, 0, 0, 0, false, 0);
                    Console.WriteLine($"[Initial Scan] Map: [{initialState.map}] | Pos: ({initialState.x:F6}, {initialState.y:F6}, {initialState.z:F6}) | Q1={initialState.q1} Q2={initialState.q2} Q3={initialState.q3}");

                    // Credentials are supplied by the user through the environment.
                    if (string.IsNullOrWhiteSpace(apiKey) || string.IsNullOrWhiteSpace(baseUrl))
                    {
                        Console.WriteLine("[Fatal] Set GRAPH_EVO_API_KEY and GRAPH_EVO_BASE_URL before starting online agent mode.");
                        return;
                    }

                    // Initialize the API client.
                    HttpClient httpClient = new HttpClient();
                    httpClient.Timeout = TimeSpan.FromSeconds(200);
                    httpClient.BaseAddress = new Uri(baseUrl);
                    httpClient.DefaultRequestHeaders.Add("Authorization", $"Bearer {apiKey}");
                    Console.WriteLine($"[System] Initialized HttpClient for {modelName}");

                    int actionCount = 0;
                    byte[] previousFrame = null;
                    int previousFrameWidth = 0;
                    int previousFrameHeight = 0;

                    string curMap = "Unknown";
                    float curX = 0, curY = 0, curZ = 0;
                    int curQ1 = 0, curQ2 = 0, curQ3 = 0;
                    int invalidActionCount = 0;
                    // int consecutiveInvalidCount = 0; 

                    int TaskFlag = commandLineTaskFlag;
                    TaskDefinition taskDefinition = LoadTaskDefinition(config.TaskCatalogPath, TaskFlag);
                    string currentTask = taskDefinition.Description;
                    _currentTaskNameForSave = taskDefinition.FolderName;
                    Console.WriteLine($"[System] Task={TaskFlag}, folder={_currentTaskNameForSave}, max_actions={taskDefinition.MaxActions}");

                    string _evolveStrategiesText = "";
                    string _evolveMacroActionsText = "";
                    string evolveFolder = Environment.GetEnvironmentVariable("GRAPH_EVO_CONFIG_MODEL") ?? modelName;
                    string evolveConfigFolder = evolveFolder;
                    int evolveConfigIndex = 1;
                    bool evolve_strategies = useGraphEvo || iteration > 0;
                    bool evolve_actions = evolve_strategies;
                    bool evolve_visuals = evolve_strategies;

                    if (iteration > 0)
                    {
                        int? selectedIdx = GetBaldBestConfigIndex(_currentTaskNameForSave);
                        if (!selectedIdx.HasValue || selectedIdx.Value < 1)
                        {
                            Console.WriteLine($"[Fatal] No valid best_idx in {scoresPath} for {_currentTaskNameForSave}. Agent stopped.");
                            return;
                        }
                        evolveConfigIndex = selectedIdx.Value;
                        evolveConfigFolder = Path.Combine(evolveFolder, $"Iteration_{iteration}");
                    }

                    if (evolve_actions)
                    {
                        string folder = Path.Combine("Log", _currentTaskNameForSave, evolveConfigFolder);
                        foreach (string name in new[] { "strategies", "macro_actions", "visual_enhancements" })
                        {
                            string file = GetConfigFilePath(folder, name, evolveConfigIndex);
                            if (!File.Exists(file))
                            {
                                Console.WriteLine($"[Fatal] Required {name} configuration is missing: {file}. Agent stopped.");
                                return;
                            }
                        }
                        Console.WriteLine($"[GraphEvo] Loading {evolveConfigFolder}/config_{evolveConfigIndex}");
                    }
                    else
                    {
                        Console.WriteLine("[ZeroShot] No evolved strategies, macros, or visual preprocessing loaded.");
                    }

                    if (evolve_strategies)
                    {
                        string strategiesPath = GetConfigFilePath(Path.Combine("Log", _currentTaskNameForSave, evolveConfigFolder), "strategies", evolveConfigIndex);
                        try
                        {
                            if (File.Exists(strategiesPath))
                            {
                                string rawStrategies = await File.ReadAllTextAsync(strategiesPath);
                                // Prepend usage instructions only when the loaded strategy text is non-empty.
                                if (!string.IsNullOrWhiteSpace(rawStrategies))
                                {
                                    _evolveStrategiesText = 
                                        "\n### EVOLVED STRATEGIES (CRITICAL) ###\n" +
                                        "The following strategies and lessons were learned from previous gameplay episodes. " +
                                        "You MUST carefully evaluate your current situation and dynamically apply the APPROPRIATE strategies. " +
                                        "Actively incorporate the relevant insights into your `reasoning` ONLY when the context matches, in order to avoid repeating past mistakes:\n\n" +
                                        rawStrategies.Trim();
                                        
                                    Console.WriteLine($"[System] Evolve strategies loaded from {strategiesPath} ({rawStrategies.Length} chars)");
                                }
                                Console.WriteLine($"[System] Evolve strategies loaded from {strategiesPath} ({_evolveStrategiesText.Length} chars)");
                            }
                            else
                            {
                                Console.WriteLine($"[System] Evolve strategies file not found: {strategiesPath}");
                            }
                        }
                        catch (Exception ex)
                        {
                            Console.WriteLine($"[System] Failed to load evolve strategies: {ex.Message}");
                        }
                    }

                    // Load dynamic macro actions.
                    if (evolve_actions)
                    {
                        string macroActionsPath = GetConfigFilePath(Path.Combine("Log", _currentTaskNameForSave, evolveConfigFolder), "macro_actions", evolveConfigIndex);
                        string loadedMacros = await LoadMacroActions(macroActionsPath);

                        // Prepend macro usage instructions only when macros were loaded successfully.
                        if (!string.IsNullOrWhiteSpace(loadedMacros))
                        {
                            _evolveMacroActionsText = 
                    @"=== ADVANCED MACRO ACTIONS (CRITICAL FOR ESCAPING DEADLOCKS) ===
                    The following macro actions were evolved from past experiences to solve complex 3D collision deadlocks that simple primitive actions cannot handle. 
                    - WHEN TO USE: If you detect you are physically stuck (e.g., facing a close-up brick wall, trapped in a corner, or your previous actions resulted in no visual progress), YOU MUST prioritize using these macros. Do NOT rely on simple 'Rotate' or 'MoveForward' to slide past walls, as game collision boxes will keep you trapped.
                    - HOW TO USE: Output the exact macro name as a string in your JSON array. Because a macro executes a long, continuous sequence of maneuvers, you should place it in the first slot and leave the remaining slots empty. 
                    Example of using a macro: {""actions"": [""EscapeWallCollision"", """", """"]}

                    Available Macros:
                    " + loadedMacros;
                        }
                        else
                        {
                            _evolveMacroActionsText = "";
                        }
                    }

                    // Load visual enhancement configuration.
                    if (evolve_visuals)
                    {
                        string visualPath = GetConfigFilePath(Path.Combine("Log", _currentTaskNameForSave, evolveConfigFolder), "visual_enhancements", evolveConfigIndex);
                        LoadVisualEnhancements(visualPath);
                    }

                    _currentEvolveConfigIndex = evolveConfigIndex;

                    int MaxActions = taskDefinition.MaxActions;


                    var firstassign = EvalAction(mapAddr, q1Addr, q2Addr, q3Addr, "Unknown", 0f, 0f, 0f, 0, 0, 0, false, invalidActionCount);
                    curMap = firstassign.map;
                    curX = firstassign.x;
                    curY = firstassign.y;
                    curZ = firstassign.z;
                    curQ1 = firstassign.q1;
                    curQ2 = firstassign.q2;
                    curQ3 = firstassign.q3;
                    
                    // Update the initial state.
                    CheckTaskStatus(taskDefinition, curMap, curQ1, curQ2, curQ3, curX, curZ);
                    Console.WriteLine("[Agent] Start control loop...");

                    while (true)
                    {

                        byte[] currentFrame = null;
                        int width = 0;
                        int height = 0;

                        byte[] leftFrame = null;
                        int leftWidth = 0;
                        int leftHeight = 0;

                        byte[] rightFrame = null;
                        int rightWidth = 0;
                        int rightHeight = 0;

                        byte[] rawCurrentFrame = null;
                        int rawCurrentWidth = 0;
                        int rawCurrentHeight = 0;

                        // Screenshot saving example (disabled).
                        // if (actionCount == MaxActions - 1)
                        // {
                        //     try
                        //     {
                        //         string timestamp = DateTime.Now.ToString("yyyyMMdd_HHmmss");
                        //         string fileName = $"screenshot_{timestamp}.bmp";
                        //         File.WriteAllBytes(fileName, ConvertBgraToBmp(previousFrame, previousFrameWidth, previousFrameHeight));
                        //         Console.WriteLine($"[System] Screenshot saved: {fileName}");
                        //     }
                        //     catch (Exception ex) { Console.WriteLine($"[Error] Failed to save screenshot: {ex.Message}"); }
                        // }
                        
                        // Read the latest screenshot.
                        lock (Graphics.Vulkan.Window.ScreenShotLock)
                        {
                            if (Graphics.Vulkan.Window.LatestFrameBuffer != null)
                            {
                                currentFrame = (byte[])Graphics.Vulkan.Window.LatestFrameBuffer.Clone();
                                width = Graphics.Vulkan.Window.LatestFrameWidth;
                                height = Graphics.Vulkan.Window.LatestFrameHeight;
                                rawCurrentFrame = (byte[])currentFrame.Clone(); // Preserve the unmodified frame.
                                rawCurrentWidth = width;
                                rawCurrentHeight = height;
                                if (evolve_visuals)
                                    currentFrame = ApplyVisualEnhancements(currentFrame, ref width, ref height, "Current Screen (Front)");
                            }
                        }
                        
                        {
                            // Capture the left view.
                            SDL2Keyboard.SetVirtualStick(StickInputId.Right, STICK_MIN, 0.0f);
                            await Task.Delay(200);
                            SDL2Keyboard.SetVirtualStick(StickInputId.Right, 0.0f, 0.0f);
                            await Task.Delay(3000);
                            lock (Graphics.Vulkan.Window.ScreenShotLock)
                            {
                                if (Graphics.Vulkan.Window.LatestFrameBuffer != null)
                                {
                                    leftFrame = (byte[])Graphics.Vulkan.Window.LatestFrameBuffer.Clone();
                                    leftWidth = Graphics.Vulkan.Window.LatestFrameWidth;
                                    leftHeight = Graphics.Vulkan.Window.LatestFrameHeight;
                                    if (evolve_visuals)
                                        leftFrame = ApplyVisualEnhancements(leftFrame, ref leftWidth, ref leftHeight, "Left View");
                                }
                            }

                            // Capture the right view.
                            SDL2Keyboard.SetVirtualStick(StickInputId.Right, STICK_MAX, 0.0f);
                            await Task.Delay(400);
                            SDL2Keyboard.SetVirtualStick(StickInputId.Right, 0.0f, 0.0f);
                            await Task.Delay(3000);
                            lock (Graphics.Vulkan.Window.ScreenShotLock)
                            {
                                if (Graphics.Vulkan.Window.LatestFrameBuffer != null)
                                {
                                    rightFrame = (byte[])Graphics.Vulkan.Window.LatestFrameBuffer.Clone();
                                    rightWidth = Graphics.Vulkan.Window.LatestFrameWidth;
                                    rightHeight = Graphics.Vulkan.Window.LatestFrameHeight;
                                    if (evolve_visuals)
                                        rightFrame = ApplyVisualEnhancements(rightFrame, ref rightWidth, ref rightHeight, "Right View");
                                }
                            }

                            // Return the camera to the center view.
                            SDL2Keyboard.SetVirtualStick(StickInputId.Right, STICK_MIN, 0.0f);
                            await Task.Delay(200);
                            SDL2Keyboard.SetVirtualStick(StickInputId.Right, 0.0f, 0.0f);
                        }

                        // Process observations and model outputs.
                        if (currentFrame != null && currentFrame.Length > 0)
                        {
                            try
                            {
                                // prompt
                                string currentPrompt = _promptAgent;

                                if (currentPrompt.Contains("{task}"))
                                    currentPrompt = currentPrompt.Replace("{task}", currentTask);
                                if (currentPrompt.Contains("{strategies}"))
                                    currentPrompt = currentPrompt.Replace("{strategies}", _evolveStrategiesText);
                                if (currentPrompt.Contains("{macro_actions}"))
                                    currentPrompt = currentPrompt.Replace("{macro_actions}", _evolveMacroActionsText);

                                Console.WriteLine("[Agent] Thinking...");

                                string responseText = "";
                                int stepInTokens = 0;
                                int stepOutTokens = 0;

                                var httpContentParts = new List<object>();
                                httpContentParts.Add(new { type = "text", text = currentPrompt });

                                if (previousFrame != null)
                                {
                                    httpContentParts.Add(new { type = "text", text = "Image 1: Previous Game Screen" });
                                    string prevBmpBase64 = Convert.ToBase64String(ConvertBgraToJpg(previousFrame, previousFrameWidth, previousFrameHeight));
                                    httpContentParts.Add(new { type = "image_url", image_url = new { url = $"data:image/jpeg;base64,{prevBmpBase64}" } });
                                    httpContentParts.Add(new { type = "text", text = "Image 2: Current Game Screen" });
                                }

                                string currBmpBase64 = Convert.ToBase64String(ConvertBgraToJpg(currentFrame, width, height));
                                httpContentParts.Add(new { type = "image_url", image_url = new { url = $"data:image/jpeg;base64,{currBmpBase64}" } });

                                if (leftFrame != null && rightFrame != null)
                                {
                                    httpContentParts.Add(new { type = "text", text = "Image 3: Current Left View" });
                                    string leftBmpBase64 = Convert.ToBase64String(ConvertBgraToJpg(leftFrame, leftWidth, leftHeight));
                                    httpContentParts.Add(new { type = "image_url", image_url = new { url = $"data:image/jpeg;base64,{leftBmpBase64}" } });
                                    httpContentParts.Add(new { type = "text", text = "Image 4: Current Right View" });
                                    string rightBmpBase64 = Convert.ToBase64String(ConvertBgraToJpg(rightFrame, rightWidth, rightHeight));
                                    httpContentParts.Add(new { type = "image_url", image_url = new { url = $"data:image/jpeg;base64,{rightBmpBase64}" } });
                                }

                                var messagesPayload = new object[]
                                {
                                    new { role = "system", content = "You are an experienced Pokemon player. Respond to the user's input." },
                                    new { role = "user", content = httpContentParts }
                                };
                                object payload;
                                if (modelName == "qwen3.6-35b-a3b")
                                {
                                    payload = new
                                    {
                                        model = modelName,
                                        messages = messagesPayload,
                                        top_p = 0.0001,
                                        seed = 42,
                                        enable_thinking = false
                                    };
                                }
                                else if (modelName == "gpt-5.4")
                                {
                                    payload = new
                                    {
                                        model = modelName,
                                        messages = messagesPayload,
                                        temperature = 0.0,
                                        top_p = 0.0001,
                                        seed = 42,
                                        reasoning_effort = "none"
                                    };
                                }
                                else if (modelName == "claude-sonnet-5-5") 
                                {
                                    payload = new
                                    {
                                        model = modelName,
                                        messages = messagesPayload,
                                        // temperature = 0.0,
                                        // top_p = 0.0001,
                                        seed = 42,
                                        thinking = new
                                        {
                                            type = "between_tools" 
                                        }
                                    };
                                }
                                else
                                {
                                    payload = new
                                    {
                                        model = modelName,
                                        messages = messagesPayload,
                                        temperature = 0.0,
                                        top_p = 0.0001,
                                        seed = 42
                                    };
                                }

                                string jsonPayload = JsonSerializer.Serialize(payload);
                                var httpContent = new StringContent(jsonPayload, Encoding.UTF8, "application/json");
                                HttpResponseMessage httpResponse = await httpClient.PostAsync("chat/completions", httpContent);
                                if (!httpResponse.IsSuccessStatusCode)
                                {
                                    // Read the error response body to diagnose missing models, invalid paths, rate limits, etc.
                                    string errorBody = await httpResponse.Content.ReadAsStringAsync();
                                    Console.WriteLine($"[API Error] HTTP {(int)httpResponse.StatusCode} {httpResponse.ReasonPhrase}");
                                    Console.WriteLine($"[API Error] Response body: {errorBody}");
                                    throw new InvalidOperationException($"API returned {(int)httpResponse.StatusCode} {httpResponse.ReasonPhrase}: {errorBody}");
                                }
                                string responseString = await httpResponse.Content.ReadAsStringAsync();

                                using JsonDocument jsonDoc = JsonDocument.Parse(responseString);
                                JsonElement root = jsonDoc.RootElement;

                                if (!root.TryGetProperty("choices", out JsonElement choicesEl))
                                {
                                    Console.WriteLine($"[API Error] Missing 'choices' in response. Full response:\n{responseString}");
                                    throw new InvalidOperationException($"LLM response missing 'choices'. Response: {responseString}");
                                }
                                if (choicesEl.GetArrayLength() == 0)
                                {
                                    Console.WriteLine($"[API Error] 'choices' array is empty. Full response:\n{responseString}");
                                    throw new InvalidOperationException($"LLM response 'choices' is empty. Response: {responseString}");
                                }
                                if (!choicesEl[0].TryGetProperty("message", out JsonElement messageEl))
                                {
                                    Console.WriteLine($"[API Error] Missing 'choices[0].message' in response. Full response:\n{responseString}");
                                    throw new InvalidOperationException($"LLM response missing 'choices[0].message'. Response: {responseString}");
                                }
                                if (!messageEl.TryGetProperty("content", out JsonElement contentEl))
                                {
                                    Console.WriteLine($"[API Error] Missing 'message.content' in response. Full response:\n{responseString}");
                                    throw new InvalidOperationException($"LLM response missing 'message.content'. Response: {responseString}");
                                }
                                responseText = contentEl.GetString();

                                if (root.TryGetProperty("usage", out JsonElement usageEl))
                                {
                                    if (usageEl.TryGetProperty("prompt_tokens", out var pt)) stepInTokens = pt.GetInt32();
                                    if (usageEl.TryGetProperty("completion_tokens", out var ct)) stepOutTokens = ct.GetInt32();
                                    if (usageEl.TryGetProperty("completion_tokens_details", out JsonElement detailsEl))
                                    {
                                        if (detailsEl.TryGetProperty("reasoning_tokens", out JsonElement rt))
                                        {
                                            Console.WriteLine($" It contains {rt.GetInt32()} tokens of deep reasoning.");
                                        }
                                    }
                                }

                                if (messageEl.TryGetProperty("reasoning_content", out JsonElement reasoningEl))
                                {
                                    string thinkingContent = reasoningEl.GetString();
                                    if (!string.IsNullOrEmpty(thinkingContent))
                                    {
                                        Console.WriteLine("==========================================");
                                        Console.WriteLine($"[ALERT] Detect Thinking Process ({thinkingContent.Length} chars)!");
                                        Console.WriteLine($"Thinking: {thinkingContent}"); 
                                        Console.WriteLine("==========================================");
                                    }
                                    else
                                    {
                                        Console.WriteLine("'reasoning_content' field is empty.");
                                    }
                                }
                                else 
                                {
                                    Console.WriteLine("No 'reasoning_content' field found.");
                                }
                            
                                previousFrameWidth = rawCurrentWidth;
                                previousFrameHeight = rawCurrentHeight;
                                if (evolve_visuals && rawCurrentFrame != null) // Use the unmodified frame as the enhancement input.
                                    previousFrame = ApplyVisualEnhancements(rawCurrentFrame, ref previousFrameWidth, ref previousFrameHeight, "Previous Screen");
                                else
                                    previousFrame = rawCurrentFrame;

                                // tokens
                                Interlocked.Add(ref _totalInputTokens, stepInTokens);
                                Interlocked.Add(ref _totalOutputTokens, stepOutTokens);
                                Console.WriteLine($"[Token] Step: {stepInTokens}+{stepOutTokens} | Total: {_totalInputTokens}+{_totalOutputTokens}");
                                Console.WriteLine($"[LLM] Response: {responseText}");

                                // Parse the JSON response.
                                string cleanJson = "";
                                string extractedReasoning = responseText;
                                ModelResponse modelResponse = null;

                                var jsonMatches = System.Text.RegularExpressions.Regex.Matches(responseText, @"\{(?:[^{}]|(?<open>\{)|(?<-open>\}))+(?(open)(?!))\}", System.Text.RegularExpressions.RegexOptions.Singleline);
                                if (jsonMatches.Count > 0)
                                {
                                    cleanJson = jsonMatches[0].Value;
                                    extractedReasoning = extractedReasoning.Replace(cleanJson, "").Replace("```json", "").Replace("```", "").Trim();
                                    cleanJson = cleanJson.Replace("{{", "{").Replace("}}", "}");
                                }
                                else
                                {
                                    Console.WriteLine("[Error] No valid JSON object found.");
                                    continue;
                                }

                                // Parse the proposed actions.
                                try
                                {
                                    modelResponse = JsonSerializer.Deserialize<ModelResponse>(cleanJson, new JsonSerializerOptions
                                    {
                                        PropertyNameCaseInsensitive = true,
                                        ReadCommentHandling = JsonCommentHandling.Skip,
                                        AllowTrailingCommas = true
                                    });
                                }
                                catch (JsonException jsonEx)
                                {
                                    Console.WriteLine($"[Error] JSON Parse Failed: {jsonEx.Message}");
                                    continue;
                                }

                                // Update the previous-action description.
                                if (modelResponse != null)
                                {
                                    string actionsStr = "[]";
                                    if (modelResponse.actions.ValueKind == JsonValueKind.Array)
                                    {
                                        var acts = new List<string>();
                                        foreach (var a in modelResponse.actions.EnumerateArray())
                                        {
                                            // Preserve strings directly; serialize object actions as JSON for logging.
                                            if (a.ValueKind == JsonValueKind.String)
                                                acts.Add(a.GetString());
                                            else 
                                                acts.Add(a.GetRawText());
                                        }
                                        actionsStr = "[" + string.Join(", ", acts) + "]";
                                    }
                                    else if (modelResponse.actions.ValueKind == JsonValueKind.String)
                                    {
                                        actionsStr = modelResponse.actions.GetString();
                                    }
                                    else if (modelResponse.actions.ValueKind == JsonValueKind.Object)
                                    {
                                        actionsStr = modelResponse.actions.GetRawText(); // Also support a response containing a single action object.
                                    }
                                    
                                    Console.WriteLine($"Last Actions: {actionsStr}\n");
                                }

                                // Execute the proposed actions.
                                if (modelResponse != null && modelResponse.actions.ValueKind != JsonValueKind.Undefined)
                                {
                                    // Choose parameterized action execution or named-action dispatch.
                                    if (isAgentDefinedAction)
                                    {
                                        await ProcessAgentDefinedActions(modelResponse.actions);
                                    }
                                    else
                                    {
                                        await ProcessActions(modelResponse.actions);
                                    }
                                    bool isMovementStep = modelResponse != null && HasMovement(modelResponse.actions);
                                    var evalResult = EvalAction(mapAddr, q1Addr, q2Addr, q3Addr, curMap, curX, curY, curZ, curQ1, curQ2, curQ3, isMovementStep, invalidActionCount);

                                    curMap = evalResult.map;
                                    curX = evalResult.x;
                                    curY = evalResult.y;
                                    curZ = evalResult.z;
                                    curQ1 = evalResult.q1;
                                    curQ2 = evalResult.q2;
                                    curQ3 = evalResult.q3;

                                    invalidActionCount = evalResult.invalidActionCount;
                                    actionCount++;
                                    Console.WriteLine($"[System] Action {actionCount} executed.");
                                    Console.WriteLine($"Current Task: {currentTask}");

                                    bool taskCompleted = CheckTaskStatus(taskDefinition, curMap, curQ1, curQ2, curQ3, curX, curZ);

                                    // Record the rollout history.
                                    lock (_historyLock)
                                    {
                                        _modelOutputHistory.Add(new HistoryEntry
                                        {
                                            ID = actionCount,
                                            RawResponse = responseText,
                                            reasoning = extractedReasoning,
                                            actions = modelResponse?.actions ?? default,
                                            HasMovement = HasMovement(modelResponse.actions),
                                            Map = curMap,
                                            X = curX,
                                            Y = curY,
                                            Z = curZ,
                                            Q1 = curQ1,
                                            Q2 = curQ2,
                                            Q3 = curQ3,
                                            invalidActionCount = invalidActionCount,
                                            TaskSuccess = taskCompleted ? 1 : 0,
                                            InputTokens = stepInTokens,
                                            OutputTokens = stepOutTokens
                                        });
                                    }

                                    // Stop when the task is completed.
                                    if (taskCompleted)
                                    {
                                        Console.WriteLine($"[System] Target Task ({TaskFlag}) Success! Saving history and exiting...");
                                        SaveHistory();
                                        // Set an exit code for the calling shell.
                                        Environment.ExitCode = 1;
                                        // Terminate the process immediately, bypassing cleanup hooks.
                                        System.Diagnostics.Process.GetCurrentProcess().Kill(); 
                                    }

                                    if (actionCount >= MaxActions)
                                    {
                                        Console.WriteLine($"[System] Reached limit. Saving history and exiting...");
                                        SaveHistory();
                                        // Set an exit code for the calling shell.
                                        Environment.ExitCode = 1;
                                        // Terminate the process immediately, bypassing cleanup hooks.
                                        System.Diagnostics.Process.GetCurrentProcess().Kill(); 
                                    }

                                }
                            }
                            catch (Exception ex)
                            {
                                Console.WriteLine($"[Agent Error] {ex.Message}");
                            }
                        }
                        else
                        {
                            // Wait briefly when no frame is available.
                            await Task.Delay(100);
                        }  
                    }
                });
            }
            else
            {
                if (PrintCoordinateLoop)
                {
                    Task.Run(async () =>
                    {
                        // The following 32 bytes contain the map name.
                        string mapSignature = "50 58 6F 0C 00 00 00 00";
                        string quest1Signature = "FE 81 6A 49 ?? ?? ?? ?? ?? ?? ?? ?? ?? ?? ?? A6 15";
                        string quest2Signature = "FE 84 6A 49 ?? ?? ?? ?? ?? ?? ?? ?? ?? ?? ?? A6 15";
                        string quest3Signature = "F2 99 E8 73 ?? ?? ?? ?? ?? ?? ?? ?? ?? ?? ?? A6 15";

                        IntPtr foundMapAddress = IntPtr.Zero;
                        string currentMapName = "Unknown";
                        IntPtr foundQuest1Address = IntPtr.Zero;
                        IntPtr foundQuest2Address = IntPtr.Zero;
                        IntPtr foundQuest3Address = IntPtr.Zero;

                        // Wait for the game to start.
                        await Task.Delay(60000); 
                        Console.WriteLine("[Monitor] Background thread started scanning.");

                        while (true)
                        {
                            try
                            {
                                // Scan for the map address.
                                if (foundMapAddress == IntPtr.Zero)
                                {
                                    var aobScanStopwatch = Stopwatch.StartNew();
                                    foundMapAddress = AobScanner.Scan(mapSignature);
                                    aobScanStopwatch.Stop();
                                    double aobScanTimeMs = aobScanStopwatch.Elapsed.TotalMilliseconds;
                                    Console.WriteLine($"[Monitor] Map Signature scan took: {aobScanTimeMs:F2} ms");

                                    if (foundMapAddress != IntPtr.Zero)
                                    {
                                        Console.WriteLine($"[Monitor] Map Signature found at: 0x{foundMapAddress.ToString("X")}");

                                        // If a target map is specified, compare its name, record scan time, and exit.
                                        string targetMap = Environment.GetEnvironmentVariable("RYU_TARGET_MAP");
                                        if (!string.IsNullOrEmpty(targetMap))
                                        {
                                            string scannedMap = ReadMapNameAtAddress(foundMapAddress);
                                            bool isMatch = scannedMap == targetMap;
                                            Console.WriteLine($"[Monitor] Target map check: scanned='{scannedMap}', target='{targetMap}', aobScanTime={aobScanTimeMs:F2}ms, match={isMatch}");
                                            string outputPath = GetNextIndexedFileName("map_scan_time_", ".txt");
                                            File.WriteAllText(outputPath, $"ScannedMap={scannedMap}\nTargetMap={targetMap}\nAobScanTimeMs={aobScanTimeMs:F2}\nMatch={isMatch}\n");
                                            // Set an exit code for the calling shell.
                                            Environment.ExitCode = 1;
                                            // Terminate the process immediately, bypassing cleanup hooks.
                                            System.Diagnostics.Process.GetCurrentProcess().Kill(); 
                                        }
                                    }
                                }

                                // Read and validate the map-name string.
                                if (foundMapAddress != IntPtr.Zero)
                                {
                                    unsafe
                                    {
                                        byte* pStringBytes = (byte*)(foundMapAddress + 8);
                                        byte[] nameBuffer = new byte[32];
                                        for(int i=0; i<32; i++) nameBuffer[i] = pStringBytes[i];
                                        string readName = System.Text.Encoding.UTF8.GetString(nameBuffer).TrimEnd('\0');

                                        // Detect map changes.
                                        if (readName != currentMapName && !string.IsNullOrEmpty(readName))
                                        {
                                            Console.WriteLine($"[System] Map Changed: '{currentMapName}' -> '{readName}'");
                                            currentMapName = readName;
                                        }

                                        // Read coordinates at offset 40.
                                        IntPtr xAddr = IntPtr.Add(foundMapAddress, 40);
                                        float x = *(float*)xAddr;
                                        float y = *(float*)(xAddr + 4);
                                        float z = *(float*)(xAddr + 8);
                                                                    
                                        Console.WriteLine($"[Monitor] Map: [{currentMapName}] | Pos: ({x:F6}, {y:F6}, {z:F6})");
                                    }
                                }

                                // Scan for the first quest-state address.
                                if (foundQuest1Address == IntPtr.Zero)
                                {
                                    foundQuest1Address = AobScanner.Scan(quest1Signature, foundMapAddress.ToInt64());
                                    if (foundQuest1Address != IntPtr.Zero)
                                    {
                                        Console.WriteLine($"[Monitor] Quest1 Signature matched at: 0x{foundQuest1Address.ToString("X")}");
                                    }
                                }

                                // Read the first quest-state value.
                                if (foundQuest1Address != IntPtr.Zero)
                                {
                                    unsafe
                                    {
                                        IntPtr quest1Addr = IntPtr.Add(foundQuest1Address, 4);
                                        int quest1Value = *(int*)quest1Addr;
                                        Console.WriteLine($" | Quest1 = {quest1Value}");
                                    }
                                }

                                // Scan for the second quest-state address.
                                if (foundQuest2Address == IntPtr.Zero)
                                {
                                    foundQuest2Address = AobScanner.Scan(quest2Signature, foundQuest1Address.ToInt64());
                                    if (foundQuest2Address != IntPtr.Zero)
                                    {
                                        Console.WriteLine($"[Monitor] Quest2 Signature matched at: 0x{foundQuest2Address.ToString("X")}");
                                    }
                                }

                                // Read the second quest-state value.
                                if (foundQuest2Address != IntPtr.Zero)
                                {
                                    unsafe
                                    {
                                        IntPtr quest2Addr = IntPtr.Add(foundQuest2Address, 4);
                                        int quest2Value = *(int*)quest2Addr;
                                        Console.WriteLine($" | Quest2 = {quest2Value}");
                                    }
                                }

                                // Scan for the third quest-state address.
                                if (foundQuest3Address == IntPtr.Zero)
                                {
                                    foundQuest3Address = AobScanner.Scan(quest3Signature, foundQuest2Address.ToInt64());
                                    if (foundQuest3Address != IntPtr.Zero)
                                    {
                                        Console.WriteLine($"[Monitor] Quest3 Signature matched at: 0x{foundQuest3Address.ToString("X")}");
                                    }
                                }

                                // Read the third quest-state value.
                                if (foundQuest3Address != IntPtr.Zero)
                                {
                                    unsafe
                                    {
                                        IntPtr quest3Addr = IntPtr.Add(foundQuest3Address, 4);
                                        int quest3Value = *(int*)quest3Addr;
                                        Console.WriteLine($" | Quest3 = {quest3Value}");
                                    }
                                }

                                // Wait longer if no state address was found.
                                if (foundMapAddress == IntPtr.Zero)
                                {
                                    await Task.Delay(2000);
                                }
                                else
                                {
                                    // Use the normal state-reading interval.
                                    await Task.Delay(1000);
                                }
                            }
                            catch (Exception ex)
                            {
                                Console.WriteLine($"[Monitor Error] {ex.Message}. Resetting scanners.");
                                foundMapAddress = IntPtr.Zero;
                                await Task.Delay(5000);
                            }
                        }
                    });
                }
            }

            // --- 3. Start the original headless entry point when requested. ---
            if (args.Length > 0 && args[0] is "--no-gui" or "nogui")
            {
                Console.WriteLine("Headless mode initiated (Without LLM attached to main thread)...");
                HeadlessRyujinx.Entrypoint(args[1..]);
                return 0;
            }

            // --- 4. Start the standard GUI. ---
            Initialize(args);
            LoggerAdapter.Register();
            IconProvider.Current.Register<FontAwesomeIconProvider>().Register<MaterialDesignIconProvider>();

            // Start the window on the UI thread.
            // The Task.Run agent loop controls the game concurrently in the background.
            return BuildAvaloniaApp().StartWithClassicDesktopLifetime(args);
        }

        private static string SanitizeFileName(string name)
        {
            foreach (char c in Path.GetInvalidFileNameChars())
            {
                name = name.Replace(c, '_');
            }
            return name.Trim();
        }

        // Two real task examples.
        private static TaskCatalog CreateExampleTaskCatalog()
        {
            return new TaskCatalog
            {
                Tasks = new List<TaskDefinition>
                {
                    new TaskDefinition
                    {
                        Id = 1,
                        FolderName = "Task_1",
                        Description = "Find the ticket gate behind two standing and talking NPCs, exit the ticket gate and walk through the main entrance.",
                        MaxActions = 360,
                        SuccessAny = new List<TaskSuccessCondition>
                        {
                            new TaskSuccessCondition { Type = "map_equals", Value = "t1" },
                        },
                    },
                    new TaskDefinition
                    {
                        Id = 14,
                        FolderName = "Task_14",
                        Description = "Find and enter the alley beside the stones, pass through the passage and enter the hotel with the yellow task marker.",
                        MaxActions = 360,
                        SuccessAny = new List<TaskSuccessCondition>
                        {
                            new TaskSuccessCondition { Type = "map_equals", Value = "t1_i001" },
                        },
                    },
                },
            };
        }

        private static TaskDefinition LoadTaskDefinition(string catalogPath, int taskId)
        {
            if (catalogPath == "builtin:examples")
            {
                TaskDefinition exampleTask = CreateExampleTaskCatalog().Tasks.SingleOrDefault(item => item.Id == taskId)
                    ?? throw new KeyNotFoundException($"Example task ID {taskId} is not defined.");
                return exampleTask;
            }

            if (!File.Exists(catalogPath))
                throw new FileNotFoundException($"Task catalog not found: {catalogPath}. Set GRAPH_EVO_TASK_CATALOG to your task catalog.", catalogPath);

            TaskCatalog catalog = JsonSerializer.Deserialize<TaskCatalog>(File.ReadAllText(catalogPath), new JsonSerializerOptions
            {
                PropertyNameCaseInsensitive = true
            }) ?? throw new InvalidDataException($"Could not parse task catalog: {catalogPath}");

            if (catalog.Tasks == null || catalog.Tasks.Count == 0)
                throw new InvalidDataException("Task catalog has no task entries.");
            if (catalog.Tasks.GroupBy(task => task.Id).Any(group => group.Count() > 1))
                throw new InvalidDataException("Task catalog contains duplicate IDs.");

            TaskDefinition task = catalog.Tasks.SingleOrDefault(item => item.Id == taskId)
                ?? throw new KeyNotFoundException($"Task ID {taskId} is not present in {catalogPath}.");
            if (string.IsNullOrWhiteSpace(task.FolderName) || task.FolderName is "." or ".."
                || task.FolderName.Contains(Path.DirectorySeparatorChar)
                || task.FolderName.Contains(Path.AltDirectorySeparatorChar)
                || task.FolderName.IndexOfAny(Path.GetInvalidFileNameChars()) >= 0)
                throw new InvalidDataException($"Task {taskId} has an unsafe folderName.");
            if (string.IsNullOrWhiteSpace(task.Description))
                throw new InvalidDataException($"Task {taskId} has no description.");
            if (task.MaxActions < 1)
                throw new InvalidDataException($"Task {taskId} maxActions must be positive.");
            if (task.SuccessAny == null || task.SuccessAny.Count == 0)
                throw new InvalidDataException($"Task {taskId} must define at least one successAny condition.");

            foreach (TaskSuccessCondition condition in task.SuccessAny)
            {
                switch (condition.Type?.ToLowerInvariant())
                {
                    case "map_equals":
                        if (string.IsNullOrWhiteSpace(condition.Value))
                            throw new InvalidDataException($"Task {taskId}: map_equals requires value.");
                        break;
                    case "quest_equals":
                        if (!new[] { "q1", "q2", "q3" }.Contains(condition.Field?.ToLowerInvariant()) || condition.IntValue == null)
                            throw new InvalidDataException($"Task {taskId}: quest_equals requires field q1/q2/q3 and intValue.");
                        break;
                    case "position_box":
                        if (condition.XMin == null || condition.XMax == null || condition.ZMin == null || condition.ZMax == null
                            || condition.XMin > condition.XMax || condition.ZMin > condition.ZMax)
                            throw new InvalidDataException($"Task {taskId}: position_box requires valid xMin/xMax/zMin/zMax.");
                        break;
                    default:
                        throw new InvalidDataException($"Task {taskId}: unsupported success condition '{condition.Type}'.");
                }
            }
            return task;
        }

        private static bool CheckTaskStatus(
            TaskDefinition task, string curMap, int curQ1, int curQ2, int curQ3,
            float curX, float curZ)
        {
            bool completed = task.SuccessAny.Any(condition => condition.Type.ToLowerInvariant() switch
            {
                "map_equals" => string.Equals(curMap, condition.Value, StringComparison.Ordinal),
                "quest_equals" => condition.Field.ToLowerInvariant() switch
                {
                    "q1" => curQ1 == condition.IntValue.Value,
                    "q2" => curQ2 == condition.IntValue.Value,
                    "q3" => curQ3 == condition.IntValue.Value,
                    _ => false,
                },
                "position_box" => curX >= condition.XMin.Value && curX <= condition.XMax.Value
                    && curZ >= condition.ZMin.Value && curZ <= condition.ZMax.Value,
                _ => false,
            });

            if (completed)
                Console.WriteLine($"[Task Check] Task {task.Id} completed by configured success rule.");
            return completed;
        }

        // Convert a BGRA byte array into JPEG bytes.
        private static byte[] ConvertBgraToJpg(byte[] bgraData, int width, int height)
        {
            if (OperatingSystem.IsLinux())
            {
                return ConvertBgraToJpgLinux(bgraData, width, height);
            }

            #pragma warning disable CA1416 // Platform-specific image conversion is guarded by the caller.
            using (var bitmap = new Bitmap(width, height, PixelFormat.Format32bppArgb))
            {
                var bitmapData = bitmap.LockBits(new Rectangle(0, 0, width, height), ImageLockMode.WriteOnly, bitmap.PixelFormat);

                // Copy directly here; account for bitmap stride when adapting this routine.
                Marshal.Copy(bgraData, 0, bitmapData.Scan0, bgraData.Length);
                bitmap.UnlockBits(bitmapData);

                using (var stream = new MemoryStream())
                {
                    bitmap.Save(stream, ImageFormat.Jpeg);
                    return stream.ToArray();
                }
            }
            #pragma warning restore CA1416 // Restore platform-compatibility diagnostics.
        }

        // Convert a BGRA byte array into PNG bytes.
        private static byte[] ConvertBgraToPng(byte[] bgraData, int width, int height)
        {
            if (OperatingSystem.IsLinux())
            {
                return ConvertBgraToPngLinux(bgraData, width, height);
            }

        #pragma warning disable CA1416
            // Use a pixel format matching the input, typically Format32bppArgb or Format32bppPArgb.
            using (var bitmap = new Bitmap(width, height, PixelFormat.Format32bppArgb))
            {
                var bitmapData = bitmap.LockBits(new Rectangle(0, 0, width, height), ImageLockMode.WriteOnly, bitmap.PixelFormat);

                // Stride padding may corrupt direct copies and produce invalid image data for API requests.
                // Handle stride explicitly if image recognition or decoding becomes unreliable.
                Marshal.Copy(bgraData, 0, bitmapData.Scan0, bgraData.Length);
                bitmap.UnlockBits(bitmapData);

                using (var stream = new MemoryStream())
                {
                    // Encode the bitmap as PNG.
                    bitmap.Save(stream, ImageFormat.Png);
                    return stream.ToArray();
                }
            }
        #pragma warning restore CA1416
        }

        private static byte[] ConvertBgraToBmp(byte[] bgraData, int width, int height)
        {
            // 1. Validate the input pixel buffer.
            int expectedPixelLen = width * height * 4;
            if (bgraData == null || bgraData.Length < expectedPixelLen) return null;

            // BMP header length.
            int headerSize = 54;
            // Total file length equals the header plus pixel data.
            int fileSize = headerSize + expectedPixelLen;

            byte[] bmpBytes = new byte[fileSize];

            using (var stream = new MemoryStream(bmpBytes))
            using (var writer = new BinaryWriter(stream))
            {
                // --- BMP Header ---
                writer.Write((ushort)0x4D42); // BM
                writer.Write(fileSize);
                writer.Write((ushort)0);
                writer.Write((ushort)0);
                writer.Write(headerSize);

                // --- Info Header ---
                writer.Write(40);
                writer.Write(width);
                writer.Write(-height); // Top-down
                writer.Write((ushort)1);
                writer.Write((ushort)32);
                writer.Write(0);
                writer.Write(expectedPixelLen);
                writer.Write(0);
                writer.Write(0);
                writer.Write(0);
                writer.Write(0);

                // --- Data ---
                // Write only pixel data, excluding excess buffer capacity.
                writer.Write(bgraData, 0, expectedPixelLen);
            }

            return bmpBytes;
        }

        private static string ReadMapNameAtAddress(IntPtr mapAddr)
        {
            byte[] nameBuffer = new byte[32];
            if (OperatingSystem.IsLinux())
            {
                if (TryReadBytesLinux(mapAddr + 8, 32, out nameBuffer))
                {
                    if (TryDecodeMapName(nameBuffer, out string mapName))
                    {
                        return mapName;
                    }
                    return System.Text.Encoding.UTF8.GetString(nameBuffer).TrimEnd('\0');
                }
            }
            else
            {
                unsafe
                {
                    byte* pStringBytes = (byte*)(mapAddr + 8);
                    for (int i = 0; i < 32; i++) nameBuffer[i] = pStringBytes[i];
                    if (TryDecodeMapName(nameBuffer, out string mapName))
                    {
                        return mapName;
                    }
                    return System.Text.Encoding.UTF8.GetString(nameBuffer).TrimEnd('\0');
                }
            }
            return null;
        }

        private static string GetNextIndexedFileName(string prefix, string extension)
        {
            int nextIndex = 1;
            foreach (string file in Directory.GetFiles(".", $"{prefix}*{extension}"))
            {
                string fileName = Path.GetFileName(file);
                string middle = fileName.Substring(prefix.Length, fileName.Length - prefix.Length - extension.Length);
                if (int.TryParse(middle, out int index) && index >= nextIndex)
                {
                    nextIndex = index + 1;
                }
            }
            return $"{prefix}{nextIndex}{extension}";
        }

        /// <summary>
        /// Reuse the scan result until the process exits; validate its availability before use.
        /// </summary>


        /// <summary>
        /// </summary>


        /// <summary>
        /// Return -1 on failure.
        /// </summary>


        private static ValueTuple<IntPtr, IntPtr, IntPtr, IntPtr> ScanAddresses()
        {
            // Match only the signature prefix, without the 32 wildcard bytes.
            string mapSignature = "50 58 6F 0C 00 00 00 00";
            string quest1Signature = "FE 81 6A 49 ?? ?? ?? ?? ?? ?? ?? ?? ?? ?? ?? A6 15";
            // string quest2Signature = "FE 84 6A 49 ?? ?? ?? ?? ?? ?? ?? ?? ?? ?? ?? A6 15";
            // string quest3Signature = "F2 99 E8 73 ?? ?? ?? ?? ?? ?? ?? ?? ?? ?? ?? A6 15";

            IntPtr foundMapAddress = IntPtr.Zero;
            IntPtr foundQuest1Address = IntPtr.Zero;
            // IntPtr foundQuest2Address = IntPtr.Zero;
            // IntPtr foundQuest3Address = IntPtr.Zero;

            int scanCount = 0;
            const int MaxScanAttempts = 3;

            Console.WriteLine("[Scan] Start scanning...");
            while (foundMapAddress == IntPtr.Zero || foundQuest1Address == IntPtr.Zero)
            {
                scanCount++;
                if (scanCount > MaxScanAttempts)
                {
                    Console.WriteLine($"[Scan Fatal] Failed to find addresses after {MaxScanAttempts} attempts.");
                    Console.WriteLine("[System] Exiting environment to prevent infinite loop...");
                    // Set an exit code for the calling shell.
                    Environment.ExitCode = 1;
                    // Terminate the process immediately, bypassing cleanup hooks.
                    System.Diagnostics.Process.GetCurrentProcess().Kill(); 
                }

                try
                {
                    if (foundMapAddress == IntPtr.Zero)
                    {
                        var aobScanStopwatch = Stopwatch.StartNew();
                        foundMapAddress = AobScanner.Scan(mapSignature);
                        aobScanStopwatch.Stop();
                        double aobScanTimeMs = aobScanStopwatch.Elapsed.TotalMilliseconds;
                        Console.WriteLine($"[Scan] Map Signature scan took: {aobScanTimeMs:F2} ms");

                        if (foundMapAddress != IntPtr.Zero)
                        {
                            Console.WriteLine($"[Scan] Map Signature found at: 0x{foundMapAddress.ToString("X")}");

                            // If a target map is specified, compare its name, record scan time, and exit.
                            string targetMap = Environment.GetEnvironmentVariable("RYU_TARGET_MAP");
                            if (!string.IsNullOrEmpty(targetMap))
                            {
                                string scannedMap = ReadMapNameAtAddress(foundMapAddress);
                                bool isMatch = scannedMap == targetMap;
                                Console.WriteLine($"[Scan] Target map check: scanned='{scannedMap}', target='{targetMap}', aobScanTime={aobScanTimeMs:F2}ms, match={isMatch}");
                                string outputPath = GetNextIndexedFileName("map_scan_time_", ".txt");
                                File.WriteAllText(outputPath, $"ScannedMap={scannedMap}\nTargetMap={targetMap}\nAobScanTimeMs={aobScanTimeMs:F2}\nMatch={isMatch}\n");
                                // Set an exit code for the calling shell.
                                Environment.ExitCode = 1;
                                // Terminate the process immediately, bypassing cleanup hooks.
                                System.Diagnostics.Process.GetCurrentProcess().Kill(); 
                            }
                        }
                    }

                    // Linux address ranges are not guaranteed to be contiguous; start each scan from zero.
                    if (foundQuest1Address == IntPtr.Zero)
                    {
                        foundQuest1Address = AobScanner.Scan(quest1Signature, 0);
                        if (foundQuest1Address != IntPtr.Zero)
                            Console.WriteLine($"[Scan] Quest1 Signature matched at: 0x{foundQuest1Address.ToString("X")}");
                    }
                }
                catch (Exception ex)
                {
                    Console.WriteLine($"[Scan Error] {ex.Message}. Resetting scanners.");
                    foundMapAddress = IntPtr.Zero;
                    foundQuest1Address = IntPtr.Zero;
                    // foundQuest2Address = IntPtr.Zero;
                    // foundQuest3Address = IntPtr.Zero;
                }
            }

            Console.WriteLine("[Scan] All addresses found successfully.");
            return (foundMapAddress, foundQuest1Address, IntPtr.Zero, IntPtr.Zero);
        }

        private static (string map, float x, float y, float z, int q1, int q2, int q3, int invalidActionCount) EvalAction(
            IntPtr mapAddr, IntPtr q1Addr, IntPtr q2Addr, IntPtr q3Addr,
            string oldMap, float oldX, float oldY, float oldZ, int oldQ1, int oldQ2, int oldQ3, bool isMovementStep, int invalidActionCount)
        {
            string currMap = "Unknown";
            float currX = 0, currY = 0, currZ = 0;
            int currQ1 = 0, currQ2 = 0, currQ3 = 0;

            if (OperatingSystem.IsLinux())
            {
                if (mapAddr != IntPtr.Zero)
                {
                    if (TryReadBytesLinux(mapAddr + 8, 32, out byte[] nameBuffer) &&
                        TryDecodeMapName(nameBuffer, out currMap))
                    {
                        if (TryReadBytesLinux(mapAddr + 40, 12, out byte[] coordBuffer))
                        {
                            currX = BitConverter.ToSingle(coordBuffer, 0);
                            currY = BitConverter.ToSingle(coordBuffer, 4);
                            currZ = BitConverter.ToSingle(coordBuffer, 8);
                        }
                    }
                    else
                    {
                        currMap = "Unknown";
                    }
                }

                if (q1Addr != IntPtr.Zero) TryReadInt32Linux(q1Addr + 4, out currQ1);
                if (q2Addr != IntPtr.Zero) TryReadInt32Linux(q2Addr + 4, out currQ2);
                if (q3Addr != IntPtr.Zero) TryReadInt32Linux(q3Addr + 4, out currQ3);
            }
            else
            {
                unsafe
                {
                    if (mapAddr != IntPtr.Zero)
                    {
                        byte* pStringBytes = (byte*)(mapAddr + 8);
                        byte[] nameBuffer = new byte[32];
                        for (int i = 0; i < 32; i++) nameBuffer[i] = pStringBytes[i];
                        currMap = System.Text.Encoding.UTF8.GetString(nameBuffer).TrimEnd('\0');

                        IntPtr xAddr = IntPtr.Add(mapAddr, 40);
                        currX = *(float*)xAddr;
                        currY = *(float*)(xAddr + 4);
                        currZ = *(float*)(xAddr + 8);
                    }

                    if (q1Addr != IntPtr.Zero) currQ1 = *(int*)(q1Addr + 4);
                    if (q2Addr != IntPtr.Zero) currQ2 = *(int*)(q2Addr + 4);
                    if (q3Addr != IntPtr.Zero) currQ3 = *(int*)(q3Addr + 4);
                }
            }

            bool isMapChanged = currMap != oldMap;
            float threshold = 0.4f;
            float thresholdSquared = threshold * threshold;

            float dx = currX - oldX;
            float dy = currY - oldY;
            float dz = currZ - oldZ;
            float distanceSquared = dx * dx + dy * dy + dz * dz;
            bool isPosChanged = distanceSquared > thresholdSquared;

            if (isMovementStep && !isMapChanged && !isPosChanged)
            {
                invalidActionCount++;
            }

            return (currMap, currX, currY, currZ, currQ1, currQ2, currQ3, invalidActionCount);
        }

        // Read Linux memory safely through /proc/self/mem instead of dereferencing potentially invalid pointers.
        private static bool TryReadBytesLinux(IntPtr address, int size, out byte[] buffer)
        {
            buffer = null;
            if (address == IntPtr.Zero || size <= 0) return false;

            try
            {
                using var fs = new FileStream("/proc/self/mem", FileMode.Open, FileAccess.Read);
                fs.Seek(address.ToInt64(), SeekOrigin.Begin);
                buffer = new byte[size];
                int read = fs.Read(buffer, 0, size);
                return read == size;
            }
            catch
            {
                buffer = null;
                return false;
            }
        }

        private static bool TryReadInt32Linux(IntPtr address, out int value)
        {
            value = 0;
            if (!TryReadBytesLinux(address, 4, out byte[] buffer)) return false;
            value = BitConverter.ToInt32(buffer, 0);
            return true;
        }

        private static bool TryDecodeMapName(byte[] buffer, out string name)
        {
            name = null;
            if (buffer == null || buffer.Length == 0) return false;

            // Find the first null terminator.
            int nullIndex = Array.IndexOf(buffer, (byte)0);

            // An initial null byte means the map name is empty, possibly while a scene is loading.
            if (nullIndex == 0) return false;

            // Use the complete buffer if no null terminator is present.
            int lengthToDecode = (nullIndex >= 0) ? nullIndex : buffer.Length;

            // Decode only the bytes preceding the null terminator.
            string utf8 = System.Text.Encoding.UTF8.GetString(buffer, 0, lengthToDecode);
            if (IsReasonableMapName(utf8))
            {
                name = utf8;
                return true;
            }

            // Also try UTF-16 LE for game strings stored as wide characters.
            string utf16 = System.Text.Encoding.Unicode.GetString(buffer, 0, lengthToDecode);
            if (IsReasonableMapName(utf16))
            {
                name = utf16;
                return true;
            }

            return false;
        }

        private static bool IsReasonableMapName(string s)
        {
            if (string.IsNullOrEmpty(s) || s.Length < 2 || s.Length > 32) return false;

            int printable = 0;
            foreach (char c in s)
            {
                if (char.IsLetterOrDigit(c) || c == ' ' || c == '_' || c == '-' || c == '.' || c == '/')
                    printable++;
            }

            return printable >= s.Length * 0.7;
        }

        private static async Task ProcessActions(JsonElement actionsElement)
        {
            List<string> commands = new List<string>();

            // 1. Handle an action array, e.g. ["MoveForward", "RotateRight"].
            if (actionsElement.ValueKind == JsonValueKind.Array)
            {
                foreach (var item in actionsElement.EnumerateArray())
                    commands.Add(item.GetString());
            }
            // 2. Handle an indexed action object, e.g. {"1": "MoveForward"}.
            else if (actionsElement.ValueKind == JsonValueKind.Object)
            {
                var sortedProps = actionsElement.EnumerateObject().OrderBy(p => p.Name).ToList();
                foreach (var prop in sortedProps)
                    commands.Add(prop.Value.GetString());
            }
            // 3. Handle actions supplied as a string, e.g. "MoveForward; RotateRight;".
            else if (actionsElement.ValueKind == JsonValueKind.String)
            {
                commands.Add(actionsElement.GetString());
            }

            // Execute the parsed commands.
            foreach (var subAction in commands)
            {
                string actionName = subAction.Trim();
                if (!string.IsNullOrEmpty(actionName))
                {
                    // Dispatch to the corresponding action API.
                    await DispatchAction(actionName);
                }
                else
                {
                    Console.WriteLine("[Action] Idle...");
                }
            }
            await Task.Delay(1000);
        }

        private static async Task DispatchAction(string actionName)
        {
            actionName = actionName.ToLower();

            // Prefer dynamically registered macro actions.
            if (_macroRegistry.TryGetValue(actionName, out var macro))
            {
                await macro();
                return;
            }

            switch (actionName)
            {
                case "moveforward":
                case "forward":
                    await Action_MoveForward();
                    break;
                case "movebackward":
                case "backward":
                    await Action_MoveBackward();
                    break;
                case "moveleft":
                case "left":
                    await Action_MoveLeft();
                    break;
                case "moveright":
                case "right":
                    await Action_MoveRight();
                    break;
                case "rotateleft":
                    await Action_RotateLeft();
                    break;
                case "rotateright":
                    await Action_RotateRight();
                    break;
                case "pressa":
                case "a":
                    await Action_PressA();
                    break;
                default:
                    Console.WriteLine($"[Warning] Unknown action: {actionName}");
                    break;
            }
        }

        private static async Task ProcessAgentDefinedActions(JsonElement actionsElement)
        {
            List<AgentActionDef> actionsToExecute = new();

            // 1. Parse the list of parameterized agent actions.
            if (actionsElement.ValueKind == JsonValueKind.Array)
            {
                foreach (var item in actionsElement.EnumerateArray())
                {
                    try 
                    {
                        // Deserialize property names case-insensitively.
                        var action = JsonSerializer.Deserialize<AgentActionDef>(item.GetRawText(), new JsonSerializerOptions { PropertyNameCaseInsensitive = true });
                        if (action != null) actionsToExecute.Add(action);
                    } 
                    catch { }
                }
            }
            else if (actionsElement.ValueKind == JsonValueKind.Object) // Also support a response containing a single action object.
            {
                try 
                {
                    var action = JsonSerializer.Deserialize<AgentActionDef>(actionsElement.GetRawText(), new JsonSerializerOptions { PropertyNameCaseInsensitive = true });
                    if (action != null) actionsToExecute.Add(action);
                } 
                catch { }
            }

            // 2. Execute the parsed actions sequentially.
            foreach (var act in actionsToExecute)
            {
                if (string.IsNullOrEmpty(act.type)) continue;

                // Clamp durations to prevent excessively long input holds.
                int durationMs = act.duration > 0 ? act.duration : 200;
                durationMs = Math.Min(durationMs, 5000); // Limit each input hold to five seconds.

                Console.WriteLine($"[Agent Defined Action] Type: {act.type}, Duration: {durationMs}ms");

                switch (act.type.ToUpper())
                {
                    case "LEFT":
                        if (act.parameters != null && act.parameters.Count >= 2)
                        {
                            float x = Math.Clamp(act.parameters[0], -1.0f, 1.0f);
                            float y = Math.Clamp(act.parameters[1], -1.0f, 1.0f);
                            SDL2Keyboard.SetVirtualStick(StickInputId.Left, x, y);
                            await Task.Delay(durationMs);
                            SDL2Keyboard.SetVirtualStick(StickInputId.Left, 0.0f, 0.0f);
                        }
                        break;

                    case "RIGHT":
                        if (act.parameters != null && act.parameters.Count >= 2)
                        {
                            float rx = Math.Clamp(act.parameters[0], -1.0f, 1.0f);
                            float ry = Math.Clamp(act.parameters[1], -1.0f, 1.0f);
                            SDL2Keyboard.SetVirtualStick(StickInputId.Right, rx, ry);
                            await Task.Delay(durationMs);
                            SDL2Keyboard.SetVirtualStick(StickInputId.Right, 0.0f, 0.0f);
                        }
                        break;

                    case "A":
                        SDL2Keyboard.SetVirtualButton(GamepadButtonInputId.A, true);
                        await Task.Delay(durationMs);
                        SDL2Keyboard.SetVirtualButton(GamepadButtonInputId.A, false);
                        break;

                    case "IDLE":
                        await Task.Delay(durationMs);
                        break;

                    default:
                        Console.WriteLine($"[Warning] Unknown agent action type: {act.type}");
                        break;
                }

                // Separate consecutive actions briefly so the emulator can recognize input release.
                await Task.Delay(50); 
            }
        }

        // 1. Move forward (left stick Y+).
        private static async Task Action_MoveForward()
        {
            Console.WriteLine("[Action API] Move Forward");
            SDL2Keyboard.SetVirtualStick(StickInputId.Left, 0.0f, STICK_MAX);
            await Task.Delay(MOVE_DURATION_MS);
            SDL2Keyboard.SetVirtualStick(StickInputId.Left, 0.0f, 0.0f);
        }

        // 2. Move backward (left stick Y-).
        private static async Task Action_MoveBackward()
        {
            Console.WriteLine("[Action API] Move Backward");
            SDL2Keyboard.SetVirtualStick(StickInputId.Left, 0.0f, STICK_MIN);
            await Task.Delay(MOVE_DURATION_MS);
            SDL2Keyboard.SetVirtualStick(StickInputId.Left, 0.0f, 0.0f);
        }

        // 3. Move left (left stick X-).
        private static async Task Action_MoveLeft()
        {
            Console.WriteLine("[Action API] Move Left");
            SDL2Keyboard.SetVirtualStick(StickInputId.Left, STICK_MIN, 0.0f);
            await Task.Delay(MOVE_DURATION_MS);
            SDL2Keyboard.SetVirtualStick(StickInputId.Left, 0.0f, 0.0f);
        }

        // 4. Move right (left stick X+).
        private static async Task Action_MoveRight()
        {
            Console.WriteLine("[Action API] Move Right");
            SDL2Keyboard.SetVirtualStick(StickInputId.Left, STICK_MAX, 0.0f);
            await Task.Delay(MOVE_DURATION_MS);
            SDL2Keyboard.SetVirtualStick(StickInputId.Left, 0.0f, 0.0f);
        }

        // 5. Look left (right stick X-).
        private static async Task Action_RotateLeft()
        {
            Console.WriteLine("[Action API] Rotate Left");
            SDL2Keyboard.SetVirtualStick(StickInputId.Right, STICK_MIN, 0.0f);
            await Task.Delay(LOOK_DURATION_MS);
            SDL2Keyboard.SetVirtualStick(StickInputId.Right, 0.0f, 0.0f);
        }

        // 6. Look right (right stick X+).
        private static async Task Action_RotateRight()
        {
            Console.WriteLine("[Action API] Rotate Right");
            SDL2Keyboard.SetVirtualStick(StickInputId.Right, STICK_MAX, 0.0f);
            await Task.Delay(LOOK_DURATION_MS);
            SDL2Keyboard.SetVirtualStick(StickInputId.Right, 0.0f, 0.0f);
        }

        // 7. Press the A button.
        private static async Task Action_PressA()
        {
            Console.WriteLine("[Action API] Press A");
            SDL2Keyboard.SetVirtualButton(GamepadButtonInputId.A, true);
            await Task.Delay(BUTTON_DURATION_MS);
            SDL2Keyboard.SetVirtualButton(GamepadButtonInputId.A, false);
        }

        // Evaluate simple macro delay expressions, such as LOOK_DURATION_MS * 2.
        private static int EvaluateMacroExpression(string expr)
        {
            if (string.IsNullOrWhiteSpace(expr)) return 0;

            string eval = expr.Trim()
                .Replace("MOVE_DURATION_MS", MOVE_DURATION_MS.ToString())
                .Replace("LOOK_DURATION_MS", LOOK_DURATION_MS.ToString())
                .Replace("BUTTON_DURATION_MS", BUTTON_DURATION_MS.ToString())
                .Replace("STICK_MAX", ((int)STICK_MAX).ToString())
                .Replace("STICK_MIN", ((int)STICK_MIN).ToString());

            // Allow only numbers, whitespace, and basic arithmetic operators.
            if (!System.Text.RegularExpressions.Regex.IsMatch(eval, @"^[\d\s\.\+\-\*/]+$"))
            {
                Console.WriteLine($"[Macro] Unsafe delay expression ignored: {expr}");
                return 0;
            }

            try
            {
                // Evaluate multiplication, addition, subtraction, or division.
                var multDiv = System.Text.RegularExpressions.Regex.Match(eval, @"^(\d+)\s*([\*/])\s*(\d+)$");
                if (multDiv.Success)
                {
                    int a = int.Parse(multDiv.Groups[1].Value);
                    int b = int.Parse(multDiv.Groups[3].Value);
                    return multDiv.Groups[2].Value == "*" ? a * b : a / b;
                }
                var addSub = System.Text.RegularExpressions.Regex.Match(eval, @"^(\d+)\s*([\+\-])\s*(\d+)$");
                if (addSub.Success)
                {
                    int a = int.Parse(addSub.Groups[1].Value);
                    int b = int.Parse(addSub.Groups[3].Value);
                    return addSub.Groups[2].Value == "+" ? a + b : a - b;
                }
                if (int.TryParse(eval, out int pure))
                    return pure;
            }
            catch { }
            Console.WriteLine($"[Macro] Failed to evaluate expression: {expr}");
            return 0;
        }

        // Classify the registered macro steps rather than guessing from a macro name.
        private static bool IsMovementAction(string name, HashSet<string> visiting = null)
        {
            name = (name ?? "").Trim().ToLowerInvariant();
            if (name.StartsWith("action_")) name = name.Substring(7);
            if (name.Length == 0) return false;
            if (_macroSteps.TryGetValue(name, out var steps))
            {
                visiting ??= new HashSet<string>(StringComparer.OrdinalIgnoreCase);
                if (!visiting.Add(name)) throw new InvalidDataException($"Recursive macro: {name}");
                try { return steps.Any(step => IsMovementAction(step, visiting)); }
                finally { visiting.Remove(name); }
            }
            return name is not ("rotateleft" or "rotateright" or "pressa" or "idle" or "wait");
        }

        private static bool HasMovement(JsonElement actions)
        {
            if (actions.ValueKind == JsonValueKind.Array)
                return actions.EnumerateArray().Any(action => HasMovement(action));
            if (actions.ValueKind == JsonValueKind.String)
                return IsMovementAction(actions.GetString());
            if (actions.ValueKind == JsonValueKind.Object)
            {
                foreach (var property in actions.EnumerateObject())
                    if (property.Name.Equals("type", StringComparison.OrdinalIgnoreCase))
                        return IsMovementAction(property.Value.GetString());
            }
            return false;
        }

        // Load and register macros from macro_actions.txt at runtime; return prompt-ready descriptions.
        private static async Task<string> LoadMacroActions(string path)
        {
            _macroRegistry.Clear();
            _macroSteps.Clear();

            if (!File.Exists(path))
            {
                Console.WriteLine($"[Macro] No macro actions file found: {path}");
                return "";
            }

            try
            {
                string content = await File.ReadAllTextAsync(path);
                // Match each macro block: [N] Action_Name ... Description: ... Code: ... { ... }.
                var macroPattern = @"\[\d+\]\s+(Action_\w+).*?Description:\s*(.*?)\s*Code:\s*(.*?)(?=\r?\n\r?\n\[\d+\]|\z)";
                var macros = System.Text.RegularExpressions.Regex.Matches(content, macroPattern, System.Text.RegularExpressions.RegexOptions.Singleline);

                int loadedCount = 0;
                var descriptions = new List<string>();
                foreach (System.Text.RegularExpressions.Match macroMatch in macros)
                {
                    string macroName = macroMatch.Groups[1].Value;
                    string shortName = macroName.StartsWith("Action_") ? macroName.Substring(7) : macroName;
                    string description = macroMatch.Groups[2].Value.Trim();
                    string codeBlock = macroMatch.Groups[3].Value;

                    descriptions.Add($"{shortName}: {description}");

                    // Extract sequential await Action_XXX() and await Task.Delay(...) statements.
                    var steps = new List<Func<Task>>();
                    var stepNames = new List<string>();
                    var lines = codeBlock.Split('\n');
                    foreach (string rawLine in lines)
                    {
                        string line = rawLine.Trim();
                        if (string.IsNullOrEmpty(line)) continue;

                        // Match an await Action_XXX(); statement.
                        var actionCall = System.Text.RegularExpressions.Regex.Match(line, @"await\s+(Action_[A-Za-z0-9_]+)\s*\(\s*\)\s*;");
                        if (actionCall.Success)
                        {
                            string baseActionName = actionCall.Groups[1].Value;
                            // Convert Action_MoveBackward to the name recognized by DispatchAction.
                            string dispatchName = baseActionName.Substring(7); // Remove the "Action_" prefix.
                            steps.Add(() => DispatchAction(dispatchName));
                            stepNames.Add(dispatchName);
                            continue;
                        }

                        // Match an await Task.Delay(EXPR); statement.
                        var delayCall = System.Text.RegularExpressions.Regex.Match(line, @"await\s+Task\.Delay\s*\((.*?)\)\s*;");
                        if (delayCall.Success)
                        {
                            string delayExpr = delayCall.Groups[1].Value.Trim();
                            int delayMs = EvaluateMacroExpression(delayExpr);
                            if (delayMs > 0)
                            {
                                steps.Add(async () => await Task.Delay(delayMs));
                                stepNames.Add("wait");
                            }
                            continue;
                        }
                    }

                    if (steps.Count > 0)
                    {
                        _macroSteps[shortName] = stepNames;
                        _macroRegistry[shortName.ToLower()] = async () =>
                        {
                            foreach (var step in steps)
                            {
                                await step();
                            }
                        };
                        loadedCount++;
                        Console.WriteLine($"[Macro] Registered: {shortName} ({steps.Count} steps)");
                    }
                }

                Console.WriteLine($"[Macro] Loaded {loadedCount} macro actions from {path}");
                return string.Join("\n", descriptions);
            }
            catch (Exception ex)
            {
                Console.WriteLine($"[Macro] Failed to load macro actions: {ex.Message}");
                return "";
            }
        }

        // Load and cache the configuration-selection score JSON.
        private static void LoadBaldScoresCache()
        {
            if (_baldScoresDoc != null) return;
            if (!File.Exists(_baldScoresPath))
            {
                Console.WriteLine($"[BaldConfig] BALD scores file not found: {_baldScoresPath}");
                return;
            }
            try
            {
                _baldScoresDoc = JsonDocument.Parse(File.ReadAllText(_baldScoresPath));
                _baldScoresRoot = _baldScoresDoc.RootElement;
                Console.WriteLine($"[BaldConfig] Loaded BALD scores from {_baldScoresPath}");
            }
            catch (Exception ex)
            {
                Console.WriteLine($"[BaldConfig] Failed to load BALD scores: {ex.Message}");
            }
        }

        // Read the selected candidate index from the per-round score JSON.
        private static int? GetBaldBestConfigIndex(string taskName)
        {
            LoadBaldScoresCache();
            if (_baldScoresDoc == null) return null;
            try
            {
                if (!_baldScoresRoot.TryGetProperty("results", out var resultsElement)) return null;
                if (!resultsElement.TryGetProperty(taskName, out var taskElement)) return null;
                // A multi-round file must select only the explicitly requested round.
                if (taskElement.TryGetProperty("per_iteration", out var rounds))
                {
                    string roundName = $"Iteration_{Environment.GetEnvironmentVariable("RYU_ITERATION")}";
                    if (!rounds.TryGetProperty(roundName, out var selectedRound)) return null;
                    taskElement = selectedRound;
                }
                if (taskElement.TryGetProperty("best_idx", out var bestIdxElement) && bestIdxElement.ValueKind == JsonValueKind.Number)
                {
                    return bestIdxElement.GetInt32();
                }
            }
            catch (Exception ex)
            {
                Console.WriteLine($"[BaldConfig] Failed to get best config for {taskName}: {ex.Message}");
            }
            return null;
        }

        // Load the visual enhancement configuration.
        private static void LoadVisualEnhancements(string path)
        {
            _visualEnhancements.Clear();
            if (!File.Exists(path))
            {
                Console.WriteLine($"[Visual] No visual enhancements file found: {path}");
                return;
            }

            try
            {
                string content = File.ReadAllText(path);
                string currentView = null;
                var currentOps = new List<VisualOp>();

                foreach (string rawLine in content.Split('\n'))
                {
                    string line = rawLine.Trim();
                    if (string.IsNullOrEmpty(line)) continue;

                    var viewMatch = System.Text.RegularExpressions.Regex.Match(line, @"^\[(.+)\]$");
                    if (viewMatch.Success)
                    {
                        if (currentView != null && currentOps.Count > 0)
                            _visualEnhancements[currentView] = currentOps;

                        currentView = viewMatch.Groups[1].Value.Trim();
                        currentOps = new List<VisualOp>();
                        continue;
                    }

                    var opMatch = System.Text.RegularExpressions.Regex.Match(line, @"^-\s+(\w+)\((.+)\)$");
                    if (opMatch.Success && currentView != null)
                    {
                        string opName = opMatch.Groups[1].Value;
                        string paramStr = opMatch.Groups[2].Value;
                        var paramDict = new Dictionary<string, object>();

                        foreach (var pair in paramStr.Split(','))
                        {
                            var kv = pair.Trim().Split('=');
                            if (kv.Length == 2)
                            {
                                string key = kv[0].Trim();
                                string val = kv[1].Trim();
                                if (int.TryParse(val, out int intVal))
                                    paramDict[key] = intVal;
                                else if (float.TryParse(val, out float floatVal))
                                    paramDict[key] = floatVal;
                                else
                                    paramDict[key] = val;
                            }
                        }

                        currentOps.Add(new VisualOp { Operation = opName, Parameters = paramDict });
                    }
                }

                if (currentView != null && currentOps.Count > 0)
                    _visualEnhancements[currentView] = currentOps;

                Console.WriteLine($"[Visual] Loaded enhancements for {_visualEnhancements.Count} views");
                foreach (var kv in _visualEnhancements)
                {
                    Console.WriteLine($"  [{kv.Key}]: {string.Join(", ", kv.Value.Select(o => o.Operation))}");
                }
            }
            catch (Exception ex)
            {
                Console.WriteLine($"[Visual] Failed to load visual enhancements: {ex.Message}");
            }
        }

        private static Bitmap BgraToBitmap(byte[] bgraData, int width, int height)
        {
            var bitmap = new Bitmap(width, height, PixelFormat.Format32bppArgb);
            var bitmapData = bitmap.LockBits(new Rectangle(0, 0, width, height), ImageLockMode.WriteOnly, bitmap.PixelFormat);
            Marshal.Copy(bgraData, 0, bitmapData.Scan0, bgraData.Length);
            bitmap.UnlockBits(bitmapData);
            return bitmap;
        }

        private static byte[] BitmapToBgra(Bitmap bitmap)
        {
            var bitmapData = bitmap.LockBits(new Rectangle(0, 0, bitmap.Width, bitmap.Height), ImageLockMode.ReadOnly, bitmap.PixelFormat);
            int bytes = bitmap.Width * bitmap.Height * 4;
            byte[] result = new byte[bytes];
            Marshal.Copy(bitmapData.Scan0, result, 0, bytes);
            bitmap.UnlockBits(bitmapData);
            return result;
        }

        private static Bitmap ApplyCenterCrop(Bitmap src, Dictionary<string, object> param)
        {
            float scale = Convert.ToSingle(param["scale"], System.Globalization.CultureInfo.InvariantCulture);
            
            int newW = Math.Max(1, (int)(src.Width * scale));
            int newH = Math.Max(1, (int)(src.Height * scale));
            int x = (src.Width - newW) / 2;
            int y = (src.Height - newH) / 2;

            // Leave interpolation and strict boundary handling unchanged.
            x = Math.Max(0, x);
            y = Math.Max(0, y);
            newW = Math.Min(newW, src.Width - x);
            newH = Math.Min(newH, src.Height - y);

            return src.Clone(new Rectangle(x, y, newW, newH), src.PixelFormat);
        }

        private static Bitmap ApplyCrop(Bitmap src, Dictionary<string, object> param)
        {
            float x_ratio = Convert.ToSingle(param["x"], System.Globalization.CultureInfo.InvariantCulture);
            float y_ratio = Convert.ToSingle(param["y"], System.Globalization.CultureInfo.InvariantCulture);
            float w_ratio = Convert.ToSingle(param["width"], System.Globalization.CultureInfo.InvariantCulture);
            float h_ratio = Convert.ToSingle(param["height"], System.Globalization.CultureInfo.InvariantCulture);

            int px = (int)(x_ratio * src.Width);
            int py = (int)(y_ratio * src.Height);
            int pw = Math.Max(1, (int)(w_ratio * src.Width));
            int ph = Math.Max(1, (int)(h_ratio * src.Height));

            // Leave interpolation and strict boundary handling unchanged.
            px = Math.Clamp(px, 0, src.Width - 1);
            py = Math.Clamp(py, 0, src.Height - 1);
            pw = Math.Clamp(pw, 1, src.Width - px); 
            ph = Math.Clamp(ph, 1, src.Height - py);

            return src.Clone(new Rectangle(px, py, pw, ph), src.PixelFormat);
        }

        private static Bitmap ApplyBrightness(Bitmap src, Dictionary<string, object> param)
        {
            float factor = Convert.ToSingle(param["factor"], System.Globalization.CultureInfo.InvariantCulture);
            var cm = new ColorMatrix(new float[][]
            {
                new float[] { factor, 0, 0, 0, 0 },
                new float[] { 0, factor, 0, 0, 0 },
                new float[] { 0, 0, factor, 0, 0 },
                new float[] { 0, 0, 0, 1, 0 },
                new float[] { 0, 0, 0, 0, 1 }
            });
            return ApplyColorMatrix(src, cm);
        }

        private static Bitmap ApplyContrast(Bitmap src, Dictionary<string, object> param)
        {
            float factor = Convert.ToSingle(param["factor"], System.Globalization.CultureInfo.InvariantCulture);
            float offset = 0.5f * (1 - factor);
            var cm = new ColorMatrix(new float[][]
            {
                new float[] { factor, 0, 0, 0, 0 },
                new float[] { 0, factor, 0, 0, 0 },
                new float[] { 0, 0, factor, 0, 0 },
                new float[] { 0, 0, 0, 1, 0 },
                new float[] { offset, offset, offset, 0, 1 }
            });
            return ApplyColorMatrix(src, cm);
        }

        private static Bitmap ApplySaturation(Bitmap src, Dictionary<string, object> param)
        {
            float factor = Convert.ToSingle(param["factor"], System.Globalization.CultureInfo.InvariantCulture);
            float lr = 0.3086f, lg = 0.6094f, lb = 0.0820f;
            float inv = 1.0f - factor;

            // GDI+ ColorMatrix: row = input channel, column = output channel
            // M[0] = INPUT Red  → [weight_to_R', weight_to_G', weight_to_B']
            // M[1] = INPUT Green→ [weight_to_R', weight_to_G', weight_to_B']
            // M[2] = INPUT Blue → [weight_to_R', weight_to_G', weight_to_B']
            var cm = new ColorMatrix(new float[][]
            {
                new float[] { inv * lr + factor, inv * lr,          inv * lr,          0, 0 },
                new float[] { inv * lg,          inv * lg + factor, inv * lg,          0, 0 },
                new float[] { inv * lb,          inv * lb,          inv * lb + factor, 0, 0 },
                new float[] { 0,                 0,                 0,                 1, 0 },
                new float[] { 0,                 0,                 0,                 0, 1 }
            });

            return ApplyColorMatrix(src, cm);
        }

        private static Bitmap ApplyColorMatrix(Bitmap src, ColorMatrix cm)
        {
            var result = new Bitmap(src.Width, src.Height, src.PixelFormat);
            using (var g = System.Drawing.Graphics.FromImage(result))
            using (var ia = new ImageAttributes())
            {
                ia.SetColorMatrix(cm);
                g.DrawImage(src, new Rectangle(0, 0, src.Width, src.Height),
                    0, 0, src.Width, src.Height, GraphicsUnit.Pixel, ia);
            }
            return result;
        }

        private static Bitmap ApplyGammaCorrection(Bitmap src, Dictionary<string, object> param)
        {
            float gamma = Convert.ToSingle(param["gamma"], System.Globalization.CultureInfo.InvariantCulture);
            
            // Precompute the lookup table for all 256 intensity values.
            byte[] lut = new byte[256];
            for (int i = 0; i < 256; i++)
            {
                float norm = i / 255.0f;
                float corrected = (float)Math.Pow(norm, 1.0f / gamma);
                lut[i] = (byte)Math.Clamp(corrected * 255, 0, 255);
            }

            var result = new Bitmap(src.Width, src.Height, src.PixelFormat);
            var srcData = src.LockBits(new Rectangle(0, 0, src.Width, src.Height), ImageLockMode.ReadOnly, src.PixelFormat);
            var dstData = result.LockBits(new Rectangle(0, 0, result.Width, result.Height), ImageLockMode.WriteOnly, result.PixelFormat);

            int srcStride = srcData.Stride;
            int dstStride = dstData.Stride;

            unsafe
            {
                byte* srcPtr = (byte*)srcData.Scan0;
                byte* dstPtr = (byte*)dstData.Scan0;

                for (int y = 0; y < src.Height; y++)
                {
                    for (int x = 0; x < src.Width; x++)
                    {
                        int srcIdx = y * srcStride + x * 4;
                        int dstIdx = y * dstStride + x * 4;

                        // Use table lookup in the inner loop instead of repeated exponentiation.
                        for (int c = 0; c < 3; c++)
                        {
                            dstPtr[dstIdx + c] = lut[srcPtr[srcIdx + c]];
                        }
                        dstPtr[dstIdx + 3] = srcPtr[srcIdx + 3];
                    }
                }
            }

            src.UnlockBits(srcData);
            result.UnlockBits(dstData);
            return result;
        }

        private static Bitmap ApplyMedianBlur(Bitmap src, Dictionary<string, object> param)
        {
            int kernel = Convert.ToInt32(param["kernel_size"]);
            int radius = kernel / 2;
            int actualDim = radius * 2 + 1;
            int kernelArea = actualDim * actualDim; // Use the effective kernel dimensions to avoid out-of-range access with even kernel sizes.

            var result = new Bitmap(src.Width, src.Height, src.PixelFormat);
            var srcData = src.LockBits(new Rectangle(0, 0, src.Width, src.Height), ImageLockMode.ReadOnly, src.PixelFormat);
            var dstData = result.LockBits(new Rectangle(0, 0, result.Width, result.Height), ImageLockMode.WriteOnly, result.PixelFormat);

            int srcStride = srcData.Stride;
            int dstStride = dstData.Stride;

            unsafe
            {
                byte* srcPtr = (byte*)srcData.Scan0;
                byte* dstPtr = (byte*)dstData.Scan0;
                // Allocate the neighborhood buffer outside the pixel loops.
                byte[] values = new byte[kernelArea]; 

                for (int y = 0; y < src.Height; y++)
                {
                    for (int x = 0; x < src.Width; x++)
                    {
                        int dstIdx = y * dstStride + x * 4;

                        for (int c = 0; c < 3; c++)
                        {
                            int count = 0;
                            for (int ky = -radius; ky <= radius; ky++)
                            {
                                for (int kx = -radius; kx <= radius; kx++)
                                {
                                    int py = Math.Clamp(y + ky, 0, src.Height - 1);
                                    int px = Math.Clamp(x + kx, 0, src.Width - 1);
                                    int srcIdx = py * srcStride + px * 4;
                                    values[count++] = srcPtr[srcIdx + c];
                                }
                            }
                            // Restore the neighborhood values for faster computation.
                            Array.Sort(values, 0, count);
                            dstPtr[dstIdx + c] = values[count / 2];
                        }
                        dstPtr[dstIdx + 3] = srcPtr[y * srcStride + x * 4 + 3]; // Copy the alpha channel directly.
                    }
                }
            }

            src.UnlockBits(srcData);
            result.UnlockBits(dstData);
            return result;
        }

        private static Bitmap ApplySharpen(Bitmap src, Dictionary<string, object> param)
        {
            float intensity = Convert.ToSingle(param["intensity"], System.Globalization.CultureInfo.InvariantCulture);
            float center = 1 + 4 * intensity;

            var result = new Bitmap(src.Width, src.Height, src.PixelFormat);
            var srcData = src.LockBits(new Rectangle(0, 0, src.Width, src.Height), ImageLockMode.ReadOnly, src.PixelFormat);
            var dstData = result.LockBits(new Rectangle(0, 0, result.Width, result.Height), ImageLockMode.WriteOnly, result.PixelFormat);

            int srcStride = srcData.Stride;
            int dstStride = dstData.Stride;

            unsafe
            {
                byte* srcPtr = (byte*)srcData.Scan0;
                byte* dstPtr = (byte*)dstData.Scan0;

                for (int y = 0; y < src.Height; y++)
                {
                    for (int x = 0; x < src.Width; x++)
                    {
                        int dstIdx = y * dstStride + x * 4;

                        for (int c = 0; c < 3; c++)
                        {
                            float sum = 0;

                            for (int ky = -1; ky <= 1; ky++)
                            {
                                for (int kx = -1; kx <= 1; kx++)
                                {
                                    int py = Math.Clamp(y + ky, 0, src.Height - 1);
                                    int px = Math.Clamp(x + kx, 0, src.Width - 1);
                                    int srcIdx = py * srcStride + px * 4;

                                    float weight = (kx == 0 && ky == 0) ? center :
                                                   (Math.Abs(kx) + Math.Abs(ky) == 1) ? -intensity : 0;
                                    sum += srcPtr[srcIdx + c] * weight;
                                }
                            }

                            dstPtr[dstIdx + c] = (byte)Math.Clamp(sum, 0, 255);
                        }
                        dstPtr[dstIdx + 3] = 255;
                    }
                }
            }

            src.UnlockBits(srcData);
            result.UnlockBits(dstData);
            return result;
        }

        private static byte[] ApplyVisualEnhancements(byte[] bgraData, ref int width, ref int height, string viewName)
        {
            if (!_visualEnhancements.TryGetValue(viewName, out var ops) || ops.Count == 0)
                return bgraData;

            if (OperatingSystem.IsLinux())
            {
                return ApplyVisualEnhancementsLinux(bgraData, ref width, ref height, viewName, ops);
            }

            Bitmap currentBitmap = BgraToBitmap(bgraData, width, height);

            foreach (var op in ops)
            {
                string opName = op.Operation.ToLower();
                Bitmap nextBitmap = currentBitmap; // Keep the current bitmap as the fallback.

                switch (opName)
                {
                    case "centercrop":
                        nextBitmap = ApplyCenterCrop(currentBitmap, op.Parameters);
                        break;
                    case "crop":
                        nextBitmap = ApplyCrop(currentBitmap, op.Parameters);
                        break;
                    case "brightness":
                        nextBitmap = ApplyBrightness(currentBitmap, op.Parameters);
                        break;
                    case "contrast":
                        nextBitmap = ApplyContrast(currentBitmap, op.Parameters);
                        break;
                    case "saturation":
                        nextBitmap = ApplySaturation(currentBitmap, op.Parameters);
                        break;
                    case "gammacorrection":
                        nextBitmap = ApplyGammaCorrection(currentBitmap, op.Parameters);
                        break;
                    case "medianblur":
                        nextBitmap = ApplyMedianBlur(currentBitmap, op.Parameters);
                        break;
                    case "sharpen":
                        nextBitmap = ApplySharpen(currentBitmap, op.Parameters);
                        break;
                    default:
                        Console.WriteLine($"[Visual] Unknown operation: {op.Operation}");
                        break;
                }

                // Dispose of the previous image after producing the next view to prevent memory leaks.
                if (nextBitmap != currentBitmap)
                {
                    currentBitmap.Dispose();
                    currentBitmap = nextBitmap;
                }
            }

            // Update width and height because crop operations can change image dimensions.
            width = currentBitmap.Width;
            height = currentBitmap.Height;

            byte[] result = BitmapToBgra(currentBitmap);
            currentBitmap.Dispose();
            return result;
        }

        // Linux image operations: SkiaSharp conversion and BGRA byte-array processing.

        private static byte[] ConvertBgraToJpgLinux(byte[] bgraData, int width, int height)
        {
            using (SKBitmap bitmap = new SKBitmap(new SKImageInfo(width, height, SKColorType.Bgra8888, SKAlphaType.Premul)))
            {
                Marshal.Copy(bgraData, 0, bitmap.GetPixels(), bgraData.Length);
                using (SKData data = bitmap.Encode(SKEncodedImageFormat.Jpeg, 90))
                {
                    return data.ToArray();
                }
            }
        }

        private static byte[] ConvertBgraToPngLinux(byte[] bgraData, int width, int height)
        {
            using (SKBitmap bitmap = new SKBitmap(new SKImageInfo(width, height, SKColorType.Bgra8888, SKAlphaType.Premul)))
            {
                Marshal.Copy(bgraData, 0, bitmap.GetPixels(), bgraData.Length);
                using (SKData data = bitmap.Encode(SKEncodedImageFormat.Png, 100))
                {
                    return data.ToArray();
                }
            }
        }

        private static byte[] ApplyVisualEnhancementsLinux(byte[] bgraData, ref int width, ref int height, string viewName, List<VisualOp> ops)
        {
            byte[] current = bgraData;
            int currentW = width;
            int currentH = height;

            foreach (var op in ops)
            {
                string opName = op.Operation.ToLower();
                byte[] next = current; // Keep the current image buffer as the fallback.

                switch (opName)
                {
                    case "centercrop":
                        float centerScale = Convert.ToSingle(op.Parameters["scale"], System.Globalization.CultureInfo.InvariantCulture);
                        int ccNewW = Math.Max(1, (int)(currentW * centerScale));
                        int ccNewH = Math.Max(1, (int)(currentH * centerScale));
                        int ccX = Math.Max(0, (currentW - ccNewW) / 2);
                        int ccY = Math.Max(0, (currentH - ccNewH) / 2);
                        ccNewW = Math.Min(ccNewW, currentW - ccX);
                        ccNewH = Math.Min(ccNewH, currentH - ccY);
                        next = CropBgra(current, currentW, currentH, ccX, ccY, ccNewW, ccNewH);
                        currentW = ccNewW;
                        currentH = ccNewH;
                        break;
                    case "crop":
                        float cx = Convert.ToSingle(op.Parameters["x"], System.Globalization.CultureInfo.InvariantCulture);
                        float cy = Convert.ToSingle(op.Parameters["y"], System.Globalization.CultureInfo.InvariantCulture);
                        float cw = Convert.ToSingle(op.Parameters["width"], System.Globalization.CultureInfo.InvariantCulture);
                        float ch = Convert.ToSingle(op.Parameters["height"], System.Globalization.CultureInfo.InvariantCulture);
                        int cropX = Math.Clamp((int)(cx * currentW), 0, currentW - 1);
                        int cropY = Math.Clamp((int)(cy * currentH), 0, currentH - 1);
                        int cropW = Math.Clamp(Math.Max(1, (int)(cw * currentW)), 1, currentW - cropX);
                        int cropH = Math.Clamp(Math.Max(1, (int)(ch * currentH)), 1, currentH - cropY);
                        next = CropBgra(current, currentW, currentH, cropX, cropY, cropW, cropH);
                        currentW = cropW;
                        currentH = cropH;
                        break;
                    case "brightness":
                        next = ApplyBrightnessBgra(current, currentW, currentH, op.Parameters);
                        break;
                    case "contrast":
                        next = ApplyContrastBgra(current, currentW, currentH, op.Parameters);
                        break;
                    case "saturation":
                        next = ApplySaturationBgra(current, currentW, currentH, op.Parameters);
                        break;
                    case "gammacorrection":
                        next = ApplyGammaCorrectionBgra(current, currentW, currentH, op.Parameters);
                        break;
                    case "medianblur":
                        next = ApplyMedianBlurBgra(current, currentW, currentH, op.Parameters);
                        break;
                    case "sharpen":
                        next = ApplySharpenBgra(current, currentW, currentH, op.Parameters);
                        break;
                    default:
                        Console.WriteLine($"[Visual] Unknown operation: {op.Operation}");
                        break;
                }

                if (next != current)
                {
                    current = next;
                }
            }

            width = currentW;
            height = currentH;
            return current;
        }

        private static byte[] CropBgra(byte[] bgraData, int srcW, int srcH, int x, int y, int dstW, int dstH)
        {
            byte[] result = new byte[dstW * dstH * 4];
            unsafe
            {
                fixed (byte* src = bgraData, dst = result)
                {
                    for (int row = 0; row < dstH; row++)
                    {
                        int srcRow = y + row;
                        if (srcRow < 0 || srcRow >= srcH) continue;
                        byte* srcRowPtr = src + (srcRow * srcW + x) * 4;
                        byte* dstRowPtr = dst + row * dstW * 4;
                        int copyBytes = dstW * 4;
                        Buffer.MemoryCopy(srcRowPtr, dstRowPtr, copyBytes, copyBytes);
                    }
                }
            }
            return result;
        }

        private static byte[] ApplyBrightnessBgra(byte[] bgraData, int width, int height, Dictionary<string, object> param)
        {
            float factor = Convert.ToSingle(param["factor"], System.Globalization.CultureInfo.InvariantCulture);
            byte[] result = new byte[bgraData.Length];

            unsafe
            {
                fixed (byte* src = bgraData, dst = result)
                {
                    int len = bgraData.Length;
                    for (int i = 0; i < len; i += 4)
                    {
                        dst[i] = (byte)Math.Clamp(src[i] * factor, 0, 255);         // B
                        dst[i + 1] = (byte)Math.Clamp(src[i + 1] * factor, 0, 255); // G
                        dst[i + 2] = (byte)Math.Clamp(src[i + 2] * factor, 0, 255); // R
                        dst[i + 3] = src[i + 3];                                    // A
                    }
                }
            }
            return result;
        }

        private static byte[] ApplyContrastBgra(byte[] bgraData, int width, int height, Dictionary<string, object> param)
        {
            float factor = Convert.ToSingle(param["factor"], System.Globalization.CultureInfo.InvariantCulture);
            float offset = 0.5f * (1 - factor) * 255f;
            byte[] result = new byte[bgraData.Length];

            unsafe
            {
                fixed (byte* src = bgraData, dst = result)
                {
                    int len = bgraData.Length;
                    for (int i = 0; i < len; i += 4)
                    {
                        dst[i] = (byte)Math.Clamp(src[i] * factor + offset, 0, 255);         // B
                        dst[i + 1] = (byte)Math.Clamp(src[i + 1] * factor + offset, 0, 255); // G
                        dst[i + 2] = (byte)Math.Clamp(src[i + 2] * factor + offset, 0, 255); // R
                        dst[i + 3] = src[i + 3];                                             // A
                    }
                }
            }
            return result;
        }

        private static byte[] ApplySaturationBgra(byte[] bgraData, int width, int height, Dictionary<string, object> param)
        {
            float factor = Convert.ToSingle(param["factor"], System.Globalization.CultureInfo.InvariantCulture);
            float lr = 0.3086f, lg = 0.6094f, lb = 0.0820f;
            float inv = 1.0f - factor;
            byte[] result = new byte[bgraData.Length];

            unsafe
            {
                fixed (byte* src = bgraData, dst = result)
                {
                    int len = bgraData.Length;
                    for (int i = 0; i < len; i += 4)
                    {
                        float b = src[i];
                        float g = src[i + 1];
                        float r = src[i + 2];
                        float lum = r * lr + g * lg + b * lb;

                        dst[i] = (byte)Math.Clamp(lum * inv + b * factor, 0, 255);     // B
                        dst[i + 1] = (byte)Math.Clamp(lum * inv + g * factor, 0, 255); // G
                        dst[i + 2] = (byte)Math.Clamp(lum * inv + r * factor, 0, 255); // R
                        dst[i + 3] = src[i + 3];                                       // A
                    }
                }
            }
            return result;
        }

        private static byte[] ApplyGammaCorrectionBgra(byte[] bgraData, int width, int height, Dictionary<string, object> param)
        {
            float gamma = Convert.ToSingle(param["gamma"], System.Globalization.CultureInfo.InvariantCulture);

            byte[] lut = new byte[256];
            for (int i = 0; i < 256; i++)
            {
                float norm = i / 255.0f;
                float corrected = (float)Math.Pow(norm, 1.0f / gamma);
                lut[i] = (byte)Math.Clamp(corrected * 255, 0, 255);
            }

            byte[] result = new byte[bgraData.Length];
            unsafe
            {
                fixed (byte* src = bgraData, dst = result)
                {
                    int len = bgraData.Length;
                    for (int i = 0; i < len; i += 4)
                    {
                        dst[i] = lut[src[i]];         // B
                        dst[i + 1] = lut[src[i + 1]]; // G
                        dst[i + 2] = lut[src[i + 2]]; // R
                        dst[i + 3] = src[i + 3];      // A
                    }
                }
            }
            return result;
        }

        private static byte[] ApplyMedianBlurBgra(byte[] bgraData, int width, int height, Dictionary<string, object> param)
        {
            int kernel = Convert.ToInt32(param["kernel_size"]);
            int radius = kernel / 2;
            int actualDim = radius * 2 + 1;
            int kernelArea = actualDim * actualDim;
            byte[] result = new byte[bgraData.Length];

            unsafe
            {
                fixed (byte* src = bgraData, dst = result)
                {
                    byte[] values = new byte[kernelArea];

                    for (int y = 0; y < height; y++)
                    {
                        for (int x = 0; x < width; x++)
                        {
                            int dstIdx = (y * width + x) * 4;

                            for (int c = 0; c < 3; c++)
                            {
                                int count = 0;
                                for (int ky = -radius; ky <= radius; ky++)
                                {
                                    for (int kx = -radius; kx <= radius; kx++)
                                    {
                                        int py = Math.Clamp(y + ky, 0, height - 1);
                                        int px = Math.Clamp(x + kx, 0, width - 1);
                                        int srcIdx = (py * width + px) * 4;
                                        values[count++] = src[srcIdx + c];
                                    }
                                }
                                Array.Sort(values, 0, count);
                                dst[dstIdx + c] = values[count / 2];
                            }
                            dst[dstIdx + 3] = src[(y * width + x) * 4 + 3]; // Alpha
                        }
                    }
                }
            }
            return result;
        }

        private static byte[] ApplySharpenBgra(byte[] bgraData, int width, int height, Dictionary<string, object> param)
        {
            float intensity = Convert.ToSingle(param["intensity"], System.Globalization.CultureInfo.InvariantCulture);
            float center = 1 + 4 * intensity;
            byte[] result = new byte[bgraData.Length];

            unsafe
            {
                fixed (byte* src = bgraData, dst = result)
                {
                    for (int y = 0; y < height; y++)
                    {
                        for (int x = 0; x < width; x++)
                        {
                            int dstIdx = (y * width + x) * 4;

                            for (int c = 0; c < 3; c++)
                            {
                                float sum = 0;

                                for (int ky = -1; ky <= 1; ky++)
                                {
                                    for (int kx = -1; kx <= 1; kx++)
                                    {
                                        int py = Math.Clamp(y + ky, 0, height - 1);
                                        int px = Math.Clamp(x + kx, 0, width - 1);
                                        int srcIdx = (py * width + px) * 4;

                                        float weight = (kx == 0 && ky == 0) ? center :
                                                       (Math.Abs(kx) + Math.Abs(ky) == 1) ? -intensity : 0;
                                        sum += src[srcIdx + c] * weight;
                                    }
                                }

                                dst[dstIdx + c] = (byte)Math.Clamp(sum, 0, 255);
                            }
                            dst[dstIdx + 3] = 255;
                        }
                    }
                }
            }
            return result;
        }

        private static void SaveHistory()
        {
            try
            {
                lock (_historyLock)
                {
                    if (_modelOutputHistory.Count > 0)
                    {
                        string taskDir = SanitizeFileName(_currentTaskNameForSave);
                        string modelDir = SanitizeFileName(_currentModelNameForSave);
                        string baseDir;
                        if (_currentIteration != 0)
                            baseDir = Path.Combine("Log", taskDir, modelDir, $"Iteration_{_currentIteration}");
                        else
                            baseDir = Path.Combine("Log", taskDir, modelDir);

                        if (!Directory.Exists(baseDir))
                        {
                            Directory.CreateDirectory(baseDir);
                        }

                        int finalIndex;
                        if (_currentIteration != 0)
                        {
                            // Iteration mode saves the rollout under its selected configuration index.
                            finalIndex = _currentEvolveConfigIndex;
                        }
                        else
                        {
                            // GraphEvo and zero-shot use the next free index to avoid overwriting prior histories.
                            int index = 0;
                            string mainFilePath;
                            do
                            {
                                mainFilePath = Path.Combine(baseDir, $"agent_history_{index}.json");
                                index++;
                            }
                            while (File.Exists(mainFilePath));
                            finalIndex = index - 1;
                        }

                        string f_agent = Path.Combine(baseDir, $"agent_history_{finalIndex}.json");

                        var options = new JsonSerializerOptions { WriteIndented = true };

                        // 1. Save the agent history.
                        File.WriteAllText(f_agent, JsonSerializer.Serialize(_modelOutputHistory, options));
                        Console.WriteLine($"[System] Agent history saved to {f_agent}");
                    }
                }
            }
            catch (Exception ex)
            {
                Console.WriteLine($"[Error] Failed to save history: {ex.Message}");
            }
        }

        // GraphEvo and iteration require the selected indexed file; never silently load another config.
        private static string GetConfigFilePath(string folder, string name, int index)
        {
            return Path.Combine(folder, $"{name}_{index}.txt");
        }

        // Return the configuration subdirectory for the current iteration.
        private static string GetEvolveConfigFolder(string evolveFolder)
        {
            if (_currentIteration != 0)
                return Path.Combine(evolveFolder, $"Iteration_{_currentIteration}");
            return evolveFolder;
        }

        public static AppBuilder BuildAvaloniaApp() =>
            AppBuilder.Configure<RyujinxApp>()
                .UsePlatformDetect()
                .With(new X11PlatformOptions
                {
                    EnableMultiTouch = true,
                    EnableIme = true,
                    EnableInputFocusProxy = Environment.GetEnvironmentVariable("XDG_CURRENT_DESKTOP") == "gamescope",
                    RenderingMode = UseHardwareAcceleration
                        ? [X11RenderingMode.Glx, X11RenderingMode.Software]
                        : [X11RenderingMode.Software]
                })
                .With(new Win32PlatformOptions
                {
                    WinUICompositionBackdropCornerRadius = 8.0f,
                    RenderingMode = UseHardwareAcceleration
                        ? [Win32RenderingMode.AngleEgl, Win32RenderingMode.Software]
                        : [Win32RenderingMode.Software]
                });

        private static void Initialize(string[] args)
        {
            // Ensure Discord presence timestamp begins at the absolute start of when Ryujinx is launched
            DiscordIntegrationModule.EmulatorStartedAt = Timestamps.Now;

            // Parse arguments
            CommandLineState.ParseArguments(args);

            if (OperatingSystem.IsMacOS())
            {
                MVKInitialization.InitializeResolver();
            }

            // Delete backup files after updating.
            Task.Run(Updater.CleanupUpdate);

            Console.Title = $"{RyujinxApp.FullAppName} Console {Version}";

            // Hook unhandled exception and process exit events.
            AppDomain.CurrentDomain.UnhandledException += (sender, e)
                => ProcessUnhandledException(sender, e.ExceptionObject as Exception, e.IsTerminating);
            TaskScheduler.UnobservedTaskException += (sender, e)
                => ProcessUnhandledException(sender, e.Exception, false);
            AppDomain.CurrentDomain.ProcessExit += (_, _) => Exit();

            // Setup base data directory.
            AppDataManager.Initialize(CommandLineState.BaseDirPathArg);

            // Initialize the configuration.
            ConfigurationState.Initialize();

            // Initialize the logger system.
            LoggerModule.Initialize();

            // Initialize Discord integration.
            DiscordIntegrationModule.Initialize();

            // Initialize SDL2 driver
            SDL2Driver.MainThreadDispatcher = action => Dispatcher.UIThread.InvokeAsync(action, DispatcherPriority.Input);

            ReloadConfig();

            WindowScaleFactor = ForceDpiAware.GetWindowScaleFactor();

            // Logging system information.
            PrintSystemInfo();

            // Enable OGL multithreading on the driver, and some other flags.
            DriverUtilities.InitDriverConfig(ConfigurationState.Instance.Graphics.BackendThreading == BackendThreading.Off);

            // Check if keys exists.
            if (!File.Exists(Path.Combine(AppDataManager.KeysDirPath, "prod.keys")))
            {
                if (!(AppDataManager.Mode == AppDataManager.LaunchMode.UserProfile && File.Exists(Path.Combine(AppDataManager.KeysDirPathUser, "prod.keys"))))
                {
                    MainWindow.ShowKeyErrorOnLoad = true;
                }
            }

            if (CommandLineState.LaunchPathArg != null)
            {
                MainWindow.DeferLoadApplication(CommandLineState.LaunchPathArg, CommandLineState.LaunchApplicationId, CommandLineState.StartFullscreenArg);
            }
        }


        public static string GetDirGameUserConfig(string gameId, bool changeFolderForGame = false)
        {
            if (string.IsNullOrEmpty(gameId))
            {
                return "";
            }

            string gameDir = Path.Combine(AppDataManager.GamesDirPath, gameId, ReleaseInformation.ConfigName);

            if (changeFolderForGame)
            {
                ConfigurationPath = gameDir;
                UseExtraConfig = true;
            }

            return gameDir;
        }

        public static void ReloadConfig()
        {

            string localConfigurationPath = Path.Combine(AppDomain.CurrentDomain.BaseDirectory, ReleaseInformation.ConfigName);
            string appDataConfigurationPath = Path.Combine(AppDataManager.BaseDirPath, ReleaseInformation.ConfigName);

            // Now load the configuration as the other subsystems are now registered
            if (File.Exists(localConfigurationPath))
            {
                ConfigurationPath = localConfigurationPath;
            }
            else if (File.Exists(appDataConfigurationPath))
            {
                ConfigurationPath = appDataConfigurationPath;
            }

            if (ConfigurationPath == null)
            {
                // No configuration, we load the default values and save it to disk
                ConfigurationPath = appDataConfigurationPath;
                Logger.Notice.Print(LogClass.Application, $"No configuration file found. Saving default configuration to: {ConfigurationPath}");

                ConfigurationState.Instance.LoadDefault();
                ConfigurationState.Instance.ToFileFormat().SaveConfig(ConfigurationPath);
            }
            else
            {
                Logger.Notice.Print(LogClass.Application, $"Loading configuration from: {ConfigurationPath}");

                if (ConfigurationFileFormat.TryLoad(ConfigurationPath, out ConfigurationFileFormat configurationFileFormat))
                {
                    ConfigurationState.Instance.Load(configurationFileFormat, ConfigurationPath);
                }
                else
                {
                    Logger.Warning?.PrintMsg(LogClass.Application, $"Failed to load config! Loading the default config instead.\nFailed config location: {ConfigurationPath}");

                    ConfigurationState.Instance.LoadDefault();
                }
            }

            // When you first load the program, copy to remember the path for the global configuration
            GlobalConfigurationPath ??= ConfigurationPath;

            UseHardwareAcceleration = ConfigurationState.Instance.EnableHardwareAcceleration;

            // Check if graphics backend was overridden
            if (CommandLineState.OverrideGraphicsBackend is not null)
                ConfigurationState.Instance.Graphics.GraphicsBackend.Value = CommandLineState.OverrideGraphicsBackend.ToLower() switch
                {
                    "opengl" => GraphicsBackend.OpenGl,
                    "vulkan" => GraphicsBackend.Vulkan,
                    _ => ConfigurationState.Instance.Graphics.GraphicsBackend
                };

            // Check if backend threading was overridden
            if (CommandLineState.OverrideBackendThreading is not null)
                ConfigurationState.Instance.Graphics.BackendThreading.Value = CommandLineState.OverrideBackendThreading.ToLower() switch
                {
                    "auto" => BackendThreading.Auto,
                    "off" => BackendThreading.Off,
                    "on" => BackendThreading.On,
                    _ => ConfigurationState.Instance.Graphics.BackendThreading
                };

            if (CommandLineState.OverrideBackendThreadingAfterReboot is not null)
            {
                BackendThreadingArg = CommandLineState.OverrideBackendThreadingAfterReboot;
            }

            // Check if docked mode was overriden.
            if (CommandLineState.OverrideDockedMode.HasValue)
                ConfigurationState.Instance.System.EnableDockedMode.Value = CommandLineState.OverrideDockedMode.Value;

            // Check if HideCursor was overridden.
            if (CommandLineState.OverrideHideCursor is not null)
                ConfigurationState.Instance.HideCursor.Value = CommandLineState.OverrideHideCursor.ToLower() switch
                {
                    "never" => HideCursorMode.Never,
                    "onidle" => HideCursorMode.OnIdle,
                    "always" => HideCursorMode.Always,
                    _ => ConfigurationState.Instance.HideCursor,
                };

            // Check if memoryManagerMode was overridden. 
            if (CommandLineState.OverrideMemoryManagerMode is not null)
                if (Enum.TryParse(CommandLineState.OverrideMemoryManagerMode, true, out MemoryManagerMode result))
                {
                    ConfigurationState.Instance.System.MemoryManagerMode.Value = result;
                }

            // Check if PPTC was overridden. 
            if (CommandLineState.OverridePPTC is not null)
                if (Enum.TryParse(CommandLineState.OverridePPTC, true, out bool result))
                {
                    ConfigurationState.Instance.System.EnablePtc.Value = result;
                }

            // Check if region was overridden. 
            if (CommandLineState.OverrideSystemRegion is not null)
                if (Enum.TryParse(CommandLineState.OverrideSystemRegion, true, out HLE.HOS.SystemState.RegionCode result))
                {
                    ConfigurationState.Instance.System.Region.Value = result.ToUI();
                }

            //Check if language was overridden. 
            if (CommandLineState.OverrideSystemLanguage is not null)
                if (Enum.TryParse(CommandLineState.OverrideSystemLanguage, true, out HLE.HOS.SystemState.SystemLanguage result))
                {
                    ConfigurationState.Instance.System.Language.Value = result.ToUI();
                }

            // Check if hardware-acceleration was overridden.
            if (CommandLineState.OverrideHardwareAcceleration != null)
                UseHardwareAcceleration = CommandLineState.OverrideHardwareAcceleration.Value;
        }

        internal static void PrintSystemInfo()
        {
            Logger.Notice.Print(LogClass.Application,  "   ___                 __    _              ");
            Logger.Notice.Print(LogClass.Application, @"  / _ \  __ __ __ __  / /   (_)  ___   ___ _");
            Logger.Notice.Print(LogClass.Application, @" / , _/ / // // // / / _ \ / /  / _ \ / _ `/");
            Logger.Notice.Print(LogClass.Application, @"/_/|_|  \_, / \_,_/ /_.__//_/  /_//_/ \_, / ");
            Logger.Notice.Print(LogClass.Application,  "       /___/                         /___/  ");


            Logger.Notice.Print(LogClass.Application, $"{RyujinxApp.FullAppName} Version: {Version}");
            Logger.Notice.Print(LogClass.Application, $".NET Runtime: {RuntimeInformation.FrameworkDescription}");
            SystemInfo.Gather().Print();

            Logger.Notice.Print(LogClass.Application, $"Logs Enabled: {Logger.GetEnabledLevels()
                    .FormatCollection(
                        x => x.ToString(),
                        separator: ", ",
                        emptyCollectionFallback: "<None>")}");

            Logger.Notice.Print(LogClass.Application,
                AppDataManager.Mode == AppDataManager.LaunchMode.Custom
                    ? $"Launch Mode: Custom Path {AppDataManager.BaseDirPath}"
                    : $"Launch Mode: {AppDataManager.Mode}");
        }

        internal static void ProcessUnhandledException(object sender, Exception initialException, bool isTerminating)
        {
            Logger.Log log = Logger.Error ?? Logger.Notice;

            List<Exception> exceptions = [];

            if (initialException is AggregateException ae)
            {
                exceptions.AddRange(ae.InnerExceptions);
            }
            else
            {
                exceptions.Add(initialException);
            }

            foreach (Exception e in exceptions)
            {
                string message = $"Unhandled exception caught: {e}";
                // ReSharper disable once ConstantConditionalAccessQualifier
                if (sender?.GetType()?.AsPrettyString() is { } senderName)
                    log.Print(LogClass.Application, message, senderName);
                else
                    log.PrintMsg(LogClass.Application, message);
            }


            if (isTerminating)
            {
                Logger.Flush();
                Exit();
            }
        }

        internal static void Exit()
        {
            DiscordIntegrationModule.Exit();

            Logger.Shutdown();
        }

    }
}

public static class AobScanner
{
    [DllImport("kernel32.dll")]
    static extern int VirtualQuery(IntPtr lpAddress, out MEMORY_BASIC_INFORMATION lpBuffer, uint dwLength);

    [StructLayout(LayoutKind.Sequential)]
    public struct MEMORY_BASIC_INFORMATION
    {
        public IntPtr BaseAddress;
        public IntPtr AllocationBase;
        public uint AllocationProtect;
        public IntPtr RegionSize;
        public uint State;
        public uint Protect;
        public uint Type;
    }

    const uint MEM_COMMIT = 0x1000;
    const uint PAGE_READWRITE = 0x04;
    const uint MEM_MAPPED = 0x40000;
    const uint MEM_PRIVATE = 0x20000; // Include private mappings, which are commonly used by emulator memory allocations.

    const long TIMEOUT_MS = 60000;

    private readonly struct MemoryRegionInfo
    {
        public IntPtr BaseAddress { get; }
        public long RegionSize { get; }

        public MemoryRegionInfo(IntPtr baseAddress, long regionSize)
        {
            BaseAddress = baseAddress;
            RegionSize = regionSize;
        }
    }

    public static IntPtr Scan(string aobPattern, long minAddress = 0)
    {
        Stopwatch sw = Stopwatch.StartNew();

        List<byte?> pattern = new List<byte?>();
        foreach (var token in aobPattern.Split(' '))
        {
            if (token == "?" || token == "??")
                pattern.Add(null);
            else
                pattern.Add(Convert.ToByte(token, 16));
        }

        Console.WriteLine($"[Scanner] Start scanning pattern length={pattern.Count} minAddress=0x{minAddress:X}...");

        foreach (MemoryRegionInfo region in EnumerateMemoryRegions(minAddress))
        {
            if (sw.ElapsedMilliseconds > TIMEOUT_MS)
            {
                Console.WriteLine($"[Scanner] Timeout! ({sw.ElapsedMilliseconds}ms)");
                return IntPtr.Zero;
            }

            IntPtr result;
            if (OperatingSystem.IsLinux())
            {
                string linuxMode = Environment.GetEnvironmentVariable("RYU_AOBSCAN_LINUX_MODE") ?? "mem";
                if (linuxMode == "pointer")
                {
                    result = ScanChunkLinuxPointer(region.BaseAddress, region.RegionSize, pattern, sw);
                }
                else if (linuxMode == "both")
                {
                    result = ScanChunkLinuxMem(region.BaseAddress, region.RegionSize, pattern, sw);
                    if (result == IntPtr.Zero)
                        result = ScanChunkLinuxPointer(region.BaseAddress, region.RegionSize, pattern, sw);
                }
                else
                {
                    // Prefer /proc/self/mem when mincore-filtered scanning still cannot locate the pattern.
                    result = ScanChunkLinuxMem(region.BaseAddress, region.RegionSize, pattern, sw);
                }
            }
            else
            {
                // Keep the address as a long instead of narrowing it to int.
                result = ScanChunk(region.BaseAddress, region.RegionSize, pattern, sw);
            }

            if (result != IntPtr.Zero)
                return result;
        }

        return IntPtr.Zero;
    }

    private static IEnumerable<MemoryRegionInfo> EnumerateMemoryRegions(long minAddress)
    {
        if (OperatingSystem.IsWindows()) return EnumerateMemoryRegionsWindows(minAddress);
        if (OperatingSystem.IsLinux()) return EnumerateMemoryRegionsLinux(minAddress);
        throw new PlatformNotSupportedException();
    }

    private static IEnumerable<MemoryRegionInfo> EnumerateMemoryRegionsWindows(long minAddress)
    {
        long maxAddress = 0x7FFFFFFFFFFF;
        MEMORY_BASIC_INFORMATION mbi = new MEMORY_BASIC_INFORMATION();
        IntPtr currentAddr = (IntPtr)minAddress;

        while (currentAddr.ToInt64() < maxAddress)
        {
            if (VirtualQuery(currentAddr, out mbi, (uint)Marshal.SizeOf(mbi)) == 0)
                yield break;

            bool isTargetType = (mbi.Type == MEM_MAPPED);

            if (mbi.State == MEM_COMMIT && mbi.Protect == PAGE_READWRITE && isTargetType)
            {
                yield return new MemoryRegionInfo(mbi.BaseAddress, mbi.RegionSize.ToInt64());
            }

            currentAddr = new IntPtr(mbi.BaseAddress.ToInt64() + mbi.RegionSize.ToInt64());
        }
    }

    private static IEnumerable<MemoryRegionInfo> EnumerateMemoryRegionsLinux(long minAddress)
    {
        const string mapsPath = "/proc/self/maps";
        if (!File.Exists(mapsPath))
        {
            Console.WriteLine("[Scanner/Linux] /proc/self/maps not found.");
            yield break;
        }

        bool verbose = Environment.GetEnvironmentVariable("RYU_AOBSCAN_VERBOSE") == "1";
        string skipSizeEnv = Environment.GetEnvironmentVariable("RYU_AOBSCAN_SKIP_SIZE_MB");
        long skipSizeThreshold = string.IsNullOrEmpty(skipSizeEnv) ? long.MaxValue : long.Parse(skipSizeEnv) * 1024 * 1024;

        var residentRanges = new List<MemoryRegionInfo>();

        foreach (string line in File.ReadLines(mapsPath))
        {
            if (string.IsNullOrWhiteSpace(line)) continue;
            string[] parts = line.Split(new[] { ' ' }, StringSplitOptions.RemoveEmptyEntries);
            if (parts.Length < 2) continue;

            string[] range = parts[0].Split('-');
            if (range.Length != 2) continue;

            if (!long.TryParse(range[0], System.Globalization.NumberStyles.HexNumber, null, out long start)) continue;
            if (!long.TryParse(range[1], System.Globalization.NumberStyles.HexNumber, null, out long end)) continue;

            if (start < minAddress) continue;

            string perms = parts[1];
            // Include readable/writable private and shared mappings, whether executable or not.
            if (perms.Length < 2 || perms[0] != 'r' || perms[1] != 'w') continue;

            long regionSize = end - start;
            if (regionSize <= 0) continue;

            if (regionSize > skipSizeThreshold)
            {
                if (verbose)
                {
                    Console.WriteLine($"[Scanner/Linux] Skip large region 0x{start:X}-0x{end:X} {perms} size={regionSize / 1024 / 1024}MB");
                }
                continue;
            }

            // Use mincore to filter non-resident pages in large mappings, avoiding slow scans and faults.
            foreach (MemoryRegionInfo subRange in GetResidentSubRanges((IntPtr)start, regionSize, verbose))
            {
                residentRanges.Add(subRange);
            }
        }

        // Merge small gaps to reduce the number of scan ranges.
        residentRanges.Sort((a, b) => a.RegionSize.CompareTo(b.RegionSize));

        if (verbose)
        {
            for (int i = 0; i < residentRanges.Count && i < 5000; i++)
            {
                var r = residentRanges[i];
                Console.WriteLine($"[Scanner/Linux] Resident range {i + 1}: 0x{r.BaseAddress.ToInt64():X} size={r.RegionSize / 1024}KB");
            }
            if (residentRanges.Count > 5000)
            {
                Console.WriteLine($"[Scanner/Linux] ... and {residentRanges.Count - 5000} more resident ranges");
            }
        }

        string skipMsg = string.IsNullOrEmpty(skipSizeEnv) ? "no size skip" : $"skipped >{skipSizeEnv}MB";
        Console.WriteLine($"[Scanner/Linux] Enumerated {residentRanges.Count} resident sub-ranges ({skipMsg}), total {residentRanges.Sum(r => r.RegionSize) / 1024 / 1024} MB (minAddress=0x{minAddress:X})");

        foreach (var range in residentRanges)
        {
            yield return range;
        }
    }

    [DllImport("libc", SetLastError = true)]
    private static extern int mincore(IntPtr addr, UIntPtr length, byte[] vec);

    private static IEnumerable<MemoryRegionInfo> GetResidentSubRanges(IntPtr baseAddr, long size, bool verbose)
    {
        const long PageSize = 4096;
        long baseAddrLong = baseAddr.ToInt64();
        long pageCount = size / PageSize;
        if (pageCount == 0) yield break;

        // Query mincore in chunks of 64K pages (256 MB) to avoid oversized vectors.
        const long MaxPagesPerCall = 64 * 1024;
        byte[] vec = new byte[MaxPagesPerCall];

        long startPage = 0;
        while (startPage < pageCount)
        {
            long currentPageCount = Math.Min(MaxPagesPerCall, pageCount - startPage);
            long chunkStart = baseAddrLong + startPage * PageSize;
            long chunkLength = currentPageCount * PageSize;

            int result;
            try
            {
                result = mincore((IntPtr)chunkStart, (UIntPtr)(ulong)chunkLength, vec);
            }
            catch
            {
                result = -1;
            }

            if (result != 0)
            {
                if (verbose)
                {
                    Console.WriteLine($"[Scanner/Linux] mincore failed for 0x{chunkStart:X} length={chunkLength / 1024 / 1024}MB");
                }
                startPage += currentPageCount;
                continue;
            }

            // Collect contiguous resident-page ranges from the mincore result.
            long runStart = -1;
            for (long i = 0; i < currentPageCount; i++)
            {
                bool resident = (vec[i] & 1) != 0;
                if (resident && runStart == -1)
                {
                    runStart = i;
                }
                else if (!resident && runStart != -1)
                {
                    long runPages = i - runStart;
                    yield return new MemoryRegionInfo(
                        (IntPtr)(chunkStart + runStart * PageSize),
                        runPages * PageSize);
                    runStart = -1;
                }
            }

            if (runStart != -1)
            {
                long runPages = currentPageCount - runStart;
                yield return new MemoryRegionInfo(
                    (IntPtr)(chunkStart + runStart * PageSize),
                    runPages * PageSize);
            }

            startPage += currentPageCount;
        }
    }

    private static unsafe IntPtr ScanChunk(IntPtr baseAddr, long size, List<byte?> pattern, Stopwatch sw)
    {
        byte* pBytes = (byte*)baseAddr;
        int patternLen = pattern.Count;

        try
        {
            for (int i = 0; i < size - patternLen; i++)
            {
                // Check the timeout inside the scan loop.
                // Avoid checking the clock on every iteration to reduce overhead.
                // Check the elapsed time approximately once per 1 MB (0x100000) of scanned data.
                if ((i & 0xFFFFF) == 0)
                {
                    if (sw.ElapsedMilliseconds > TIMEOUT_MS)
                    {
                        return IntPtr.Zero; // Return a null pointer immediately on timeout.
                    }
                }

                bool found = true;
                for (int j = 0; j < patternLen; j++)
                {
                    if (pattern[j].HasValue && pattern[j].Value != pBytes[i + j])
                    {
                        found = false;
                        break;
                    }
                }

                if (found)
                {
                    return IntPtr.Add(baseAddr, i);
                }
            }
        }
        catch
        {
            // Ignore invalid-memory access failures.
        }

        return IntPtr.Zero;
    }

    // Linux pointer scanning directly accesses process memory; mapped and resident pages are safer.
    private static unsafe IntPtr ScanChunkLinuxPointer(IntPtr baseAddr, long size, List<byte?> pattern, Stopwatch sw)
    {
        byte* pBytes = (byte*)baseAddr;
        int patternLen = pattern.Count;

        try
        {
            return ScanChunkNaivePointer(pBytes, baseAddr.ToInt64(), size, pattern, sw);
        }
        catch (Exception ex)
        {
            if (Environment.GetEnvironmentVariable("RYU_AOBSCAN_VERBOSE") == "1")
            {
                Console.WriteLine($"[Scanner/Linux] Pointer scan exception at 0x{baseAddr.ToInt64():X}: {ex.Message}");
            }
        }

        return IntPtr.Zero;
    }

    // Read through /proc/self/mem; some inaccessible or non-resident pages may return zeros.
    private static IntPtr ScanChunkLinuxMem(IntPtr baseAddr, long size, List<byte?> pattern, Stopwatch sw)
    {
        const string memPath = "/proc/self/mem";
        const int chunkSize = 8 * 1024 * 1024; // 8 MB
        int patternLen = pattern.Count;

        if (patternLen == 0 || size < patternLen) return IntPtr.Zero;

        try
        {
            using FileStream memStream = new FileStream(memPath, FileMode.Open, FileAccess.Read);

            long regionStart = baseAddr.ToInt64();
            long regionEnd = regionStart + size;
            long pos = regionStart;
            bool verbose = Environment.GetEnvironmentVariable("RYU_AOBSCAN_VERBOSE") == "1";

            while (pos < regionEnd)
            {
                if (sw.ElapsedMilliseconds > TIMEOUT_MS) return IntPtr.Zero;

                long chunkStart = pos;
                int readSize = (int)Math.Min(chunkSize + patternLen - 1, regionEnd - chunkStart);
                if (readSize < patternLen) break;

                memStream.Seek(chunkStart, SeekOrigin.Begin);
                byte[] buffer = new byte[readSize];
                int bytesRead = memStream.Read(buffer, 0, readSize);

                if (bytesRead == 0)
                {
                    if (verbose)
                    {
                        Console.WriteLine($"[Scanner/Linux] Read 0 bytes at 0x{chunkStart:X}, skipping rest of region 0x{regionStart:X}-0x{regionEnd:X}");
                    }
                    break;
                }

                if (bytesRead < patternLen) break;

                IntPtr result = ScanChunkNaiveBuffer(buffer, bytesRead, chunkStart, pattern, sw);
                if (result != IntPtr.Zero)
                    return result;

                pos += chunkSize;
            }
        }
        catch (Exception ex)
        {
            if (Environment.GetEnvironmentVariable("RYU_AOBSCAN_VERBOSE") == "1")
            {
                Console.WriteLine($"[Scanner/Linux] /proc/self/mem exception reading region 0x{baseAddr.ToInt64():X} size={size}: {ex.Message}");
            }
        }

        return IntPtr.Zero;
    }

    // Pointer-based signature scan; avoid overly short fixed prefixes composed entirely of wildcards.
    private static unsafe IntPtr ScanChunkNaivePointer(byte* pBytes, long baseAddr, long size, List<byte?> pattern, Stopwatch sw)
    {
        int patternLen = pattern.Count;
        for (long i = 0; i < size - patternLen; i++)
        {
            if ((i & 0xFFFFF) == 0 && sw.ElapsedMilliseconds > TIMEOUT_MS)
                return IntPtr.Zero;

            bool found = true;
            for (int j = 0; j < patternLen; j++)
            {
                if (pattern[j].HasValue && pattern[j].Value != pBytes[i + j])
                {
                    found = false;
                    break;
                }
            }

            if (found)
                return (IntPtr)(baseAddr + i);
        }

        return IntPtr.Zero;
    }

    // Managed-array signature scan.
    private static IntPtr ScanChunkNaiveBuffer(byte[] buffer, int bytesRead, long chunkStart, List<byte?> pattern, Stopwatch sw)
    {
        int patternLen = pattern.Count;
        for (int i = 0; i <= bytesRead - patternLen; i++)
        {
            if ((i & 0xFFFFF) == 0 && sw.ElapsedMilliseconds > TIMEOUT_MS)
                return IntPtr.Zero;

            bool found = true;
            for (int j = 0; j < patternLen; j++)
            {
                if (pattern[j].HasValue && pattern[j].Value != buffer[i + j])
                {
                    found = false;
                    break;
                }
            }

            if (found)
                return (IntPtr)(chunkStart + i);
        }

        return IntPtr.Zero;
    }
}
