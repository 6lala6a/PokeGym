using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;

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
    // Windows scans committed read/write mapped regions only.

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
        if (IntPtr.Size != 8) throw new PlatformNotSupportedException("Use a 64-bit process.");
        if (string.IsNullOrWhiteSpace(aobPattern)) throw new ArgumentException("The pattern must not be empty.", nameof(aobPattern));
        if (minAddress < 0) throw new ArgumentOutOfRangeException(nameof(minAddress));
        Stopwatch sw = Stopwatch.StartNew();

        List<byte?> pattern = new List<byte?>();
        foreach (var token in aobPattern.Split(' ', StringSplitOptions.RemoveEmptyEntries))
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
                    // Read resident ranges through /proc/self/mem by default.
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

        // Scan smaller resident ranges first.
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
            for (long i = 0; i <= size - patternLen; i++)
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
                    return (IntPtr)(baseAddr.ToInt64() + i);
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

    // Naive pointer-based matching, including whole-byte wildcards.
    private static unsafe IntPtr ScanChunkNaivePointer(byte* pBytes, long baseAddr, long size, List<byte?> pattern, Stopwatch sw)
    {
        int patternLen = pattern.Count;
        for (long i = 0; i <= size - patternLen; i++)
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
