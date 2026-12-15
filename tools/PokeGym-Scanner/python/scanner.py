"""Read-only process memory scanning, independent of the agent runtime.

Supports Windows (Win32 process APIs) and Linux (/proc/<pid>), on 64-bit Python.
"""

import ctypes
from ctypes import wintypes
import math
import os
import struct
import sys
import time


class MEMORY_BASIC_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("BaseAddress", ctypes.c_void_p),
        ("AllocationBase", ctypes.c_void_p),
        ("AllocationProtect", wintypes.DWORD),
        ("RegionSize", ctypes.c_size_t),
        ("State", wintypes.DWORD),
        ("Protect", wintypes.DWORD),
        ("Type", wintypes.DWORD),
    ]


def parse_pattern(text):
    """Parse hexadecimal bytes and whole-byte ? / ?? wildcards."""
    tokens = text.split()
    if not tokens:
        raise ValueError("The pattern must not be empty.")
    pattern = []
    for token in tokens:
        if token in ("?", "??"):
            pattern.append(None)
        elif len(token) == 2 and all(c in "0123456789abcdefABCDEF" for c in token):
            pattern.append(int(token, 16))
        else:
            raise ValueError(f"Invalid pattern token: {token!r}")
    return pattern


def scan_pattern_in_memory(data, pattern):
    """Yield matching offsets, including overlapping and final-position matches."""
    if not pattern:
        raise ValueError("The pattern must not be empty.")
    if all(value is not None for value in pattern):
        target = bytes(pattern)
        pos = data.find(target)
        while pos >= 0:
            yield pos
            pos = data.find(target, pos + 1)
    else:
        for pos in range(len(data) - len(pattern) + 1):
            if all(value is None or data[pos + i] == value for i, value in enumerate(pattern)):
                yield pos


def valid_coordinates(coordinates, x_min, x_max):
    return (all(value is not None and math.isfinite(value) for value in coordinates)
            and x_min <= coordinates[0] <= x_max)


class _ProcessMemoryBase:
    """Shared interface and scan helpers for the platform-specific backends."""

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        raise NotImplementedError

    def read(self, address, size):
        raise NotImplementedError

    def regions(self, min_address=0, include_private=False):
        raise NotImplementedError

    def read_string(self, address, size=32):
        return self.read(address, size).split(b"\0", 1)[0].decode("utf-8", errors="replace")

    def coordinates(self, address):
        data = self.read(address, 12)
        return struct.unpack("<fff", data) if len(data) == 12 else (None, None, None)

    def scan(self, pattern, min_address=0, timeout=300, include_private=False, chunk_size=1024 * 1024):
        """Yield absolute addresses; overlap reads to preserve chunk-boundary matches.

        Timeout is cooperative: it is checked between reads and matches, not during
        a single OS read or Python wildcard search. Unreadable bytes are skipped.
        """
        if not pattern or chunk_size <= 0 or timeout < 0 or min_address < 0:
            raise ValueError("Invalid scan parameters.")
        started = time.monotonic()
        for base, size in self.regions(min_address, include_private):
            end = base + size
            for address in range(base, end, chunk_size):
                if timeout and time.monotonic() - started >= timeout:
                    raise TimeoutError("Memory scan timed out.")
                data = self.read(address, min(chunk_size + len(pattern) - 1, end - address))
                for offset in scan_pattern_in_memory(data, pattern):
                    if timeout and time.monotonic() - started >= timeout:
                        raise TimeoutError("Memory scan timed out.")
                    if offset < chunk_size:
                        yield address + offset


class _ProcessMemoryWindows(_ProcessMemoryBase):
    """Open a 64-bit Windows process with query/read permissions only."""

    def __init__(self, process_name="Ryujinx.exe", pid=None):
        if sys.platform != "win32" or ctypes.sizeof(ctypes.c_void_p) != 8:
            raise OSError("Live scanning requires Windows and 64-bit Python.")
        self.kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        self.psapi = ctypes.WinDLL("psapi", use_last_error=True)
        self.kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        self.kernel.OpenProcess.restype = wintypes.HANDLE
        self.kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        self.kernel.CloseHandle.restype = wintypes.BOOL
        self.kernel.VirtualQueryEx.argtypes = [wintypes.HANDLE, ctypes.c_void_p,
                                              ctypes.POINTER(MEMORY_BASIC_INFORMATION), ctypes.c_size_t]
        self.kernel.VirtualQueryEx.restype = ctypes.c_size_t
        self.kernel.ReadProcessMemory.argtypes = [wintypes.HANDLE, ctypes.c_void_p,
                                                 ctypes.c_void_p, ctypes.c_size_t,
                                                 ctypes.POINTER(ctypes.c_size_t)]
        self.kernel.ReadProcessMemory.restype = wintypes.BOOL
        self.psapi.EnumProcesses.argtypes = [ctypes.POINTER(wintypes.DWORD), wintypes.DWORD,
                                            ctypes.POINTER(wintypes.DWORD)]
        self.psapi.EnumProcesses.restype = wintypes.BOOL
        self.psapi.GetModuleBaseNameW.argtypes = [wintypes.HANDLE, wintypes.HMODULE,
                                                wintypes.LPWSTR, wintypes.DWORD]
        self.psapi.GetModuleBaseNameW.restype = wintypes.DWORD
        self.pid = pid if pid is not None else self.find_process_id(process_name)
        self.handle = self.kernel.OpenProcess(0x0400 | 0x0010, False, self.pid)
        if not self.handle:
            raise ctypes.WinError(ctypes.get_last_error())

    def find_process_id(self, name):
        capacity = 4096
        while True:
            pids = (wintypes.DWORD * capacity)()
            returned = wintypes.DWORD()
            if not self.psapi.EnumProcesses(pids, ctypes.sizeof(pids), ctypes.byref(returned)):
                raise ctypes.WinError(ctypes.get_last_error())
            if returned.value < ctypes.sizeof(pids):
                break
            capacity *= 2
        for pid in pids[:returned.value // ctypes.sizeof(wintypes.DWORD)]:
            handle = self.kernel.OpenProcess(0x0400 | 0x0010, False, pid)
            if not handle:
                continue
            try:
                buffer = ctypes.create_unicode_buffer(1024)
                if self.psapi.GetModuleBaseNameW(handle, None, buffer, len(buffer)):
                    if buffer.value.lower() == name.lower():
                        return pid
            finally:
                self.kernel.CloseHandle(handle)
        raise OSError(f"Process not found or inaccessible: {name}")

    def close(self):
        self.kernel.CloseHandle(self.handle)

    def read(self, address, size):
        buffer = ctypes.create_string_buffer(size)
        count = ctypes.c_size_t()
        self.kernel.ReadProcessMemory(self.handle, address, buffer, size, ctypes.byref(count))
        return buffer.raw[:count.value]

    def regions(self, min_address=0, include_private=False):
        current = min_address
        info = MEMORY_BASIC_INFORMATION()
        while current < 0x7FFFFFFFFFFF:
            if not self.kernel.VirtualQueryEx(self.handle, current, ctypes.byref(info), ctypes.sizeof(info)):
                break
            base, size = info.BaseAddress or 0, info.RegionSize
            # Scan committed, read/write, mapped regions only.
            types = (0x40000, 0x20000) if include_private else (0x40000,)
            if info.State == 0x1000 and info.Protect == 0x04 and info.Type in types:
                start = max(base, min_address)
                yield start, base + size - start
            if size == 0 or base + size <= current:
                break
            current = base + size


class _ProcessMemoryLinux(_ProcessMemoryBase):
    """Open a Linux process read-only through /proc/<pid>/mem.

    Opening the memory file is subject to the usual ptrace access checks: run
    as the same user as the target, or grant access via CAP_SYS_PTRACE or a
    permissive kernel.yama.ptrace_scope setting.
    """

    def __init__(self, process_name="Ryujinx", pid=None):
        if sys.platform != "linux" or ctypes.sizeof(ctypes.c_void_p) != 8:
            raise OSError("Live scanning on Linux requires 64-bit Python.")
        self.pid = pid if pid is not None else self.find_process_id(process_name)
        try:
            self._mem_fd = os.open(f"/proc/{self.pid}/mem", os.O_RDONLY)
        except FileNotFoundError:
            raise OSError(f"Process not found: PID {self.pid}") from None
        except PermissionError:
            raise OSError(
                f"Cannot open /proc/{self.pid}/mem; run as the same user as the "
                "target process or grant ptrace access (see README)."
            ) from None

    def find_process_id(self, name):
        name = name.lower()
        for entry in os.listdir("/proc"):
            if not entry.isdigit():
                continue
            pid = int(entry)
            candidates = []
            try:
                candidates.append(os.path.basename(os.readlink(f"/proc/{pid}/exe")))
            except OSError:
                pass
            try:
                with open(f"/proc/{pid}/comm") as comm:
                    candidates.append(comm.read().strip())
            except OSError:
                pass
            if any(candidate.lower() == name for candidate in candidates):
                return pid
        raise OSError(f"Process not found or inaccessible: {name}")

    def close(self):
        os.close(self._mem_fd)

    def read(self, address, size):
        try:
            return os.pread(self._mem_fd, size, address)
        except OSError:
            return b""

    def regions(self, min_address=0, include_private=False):
        # Scan every readable/writable mapping, matching the C# Linux scanner;
        # include_private only affects the Windows filter.
        with open(f"/proc/{self.pid}/maps") as maps:
            for line in maps:
                fields = line.split()
                if len(fields) < 2:
                    continue
                bounds = fields[0].split("-")
                if len(bounds) != 2:
                    continue
                try:
                    start, end = int(bounds[0], 16), int(bounds[1], 16)
                except ValueError:
                    continue
                perms = fields[1]
                if len(perms) < 2 or perms[0] != "r" or perms[1] != "w":
                    continue
                if end <= start:
                    continue
                start = max(start, min_address)
                if start < end:
                    yield start, end - start


_DEFAULT_PROCESS_NAME = "Ryujinx.exe" if sys.platform == "win32" else "Ryujinx"


def ProcessMemory(process_name=_DEFAULT_PROCESS_NAME, pid=None):
    """Open the target process read-only, using the backend for this platform."""
    if sys.platform == "win32":
        return _ProcessMemoryWindows(process_name, pid)
    if sys.platform == "linux":
        return _ProcessMemoryLinux(process_name, pid)
    raise OSError(f"Live scanning is not supported on {sys.platform!r}.")


def add_process_arguments(parser):
    parser.add_argument("--process", default=_DEFAULT_PROCESS_NAME, help="Target executable name.")
    parser.add_argument("--pid", type=int, help="Use a specific PID instead of process-name lookup.")
    parser.add_argument("--min-address", type=lambda value: int(value, 0), default=0)
    parser.add_argument("--timeout", type=float, default=300, help="Scan timeout in seconds; 0 disables it.")
    parser.add_argument("--include-private", action="store_true",
                        help="Windows only: also inspect committed private memory.")


def scan_arguments(args):
    if args.min_address < 0 or args.timeout < 0 or (args.pid is not None and args.pid <= 0):
        raise ValueError("Addresses/timeouts must be nonnegative and PIDs positive.")
    return dict(min_address=args.min_address, timeout=args.timeout, include_private=args.include_private)
