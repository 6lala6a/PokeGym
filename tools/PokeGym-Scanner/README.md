# PokeGym Scanner

Standalone signature discovery and runtime memory scanning tools extracted from
the PokeGym / GraphEvo research project. They do not depend on the GraphEvo
method package or a Ryujinx source checkout.

## Contents

- `python/find_stable_signature.py`: discover candidate signatures from a known
  map string and an approximate character X-coordinate range.
- `python/aob_scan.py`: scan known hexadecimal signatures, wildcard patterns,
  reference quest patterns, or a map string; optionally monitor map/coordinates.
- `python/scanner.py`: shared process reader (Windows and Linux) and
  pattern-matching code.
- `csharp/AobScanner.cs`: in-process Windows/Linux scanner for embedding in the
  evaluator process.

## Python diagnostic tools

Use **64-bit Python 3.9+ on Windows or Linux**. No third-party packages are
required. Run from this directory with the emulator and game already running.
Process-name lookup uses the first accessible match (default `Ryujinx.exe` on
Windows, `Ryujinx` on Linux); use `--pid` when several instances exist. Run at
the same permission level as the target process. The tools do not request
elevation automatically.

On Linux the tools read the target through `/proc/<pid>/maps` and
`/proc/<pid>/mem`. Opening the memory file is subject to the usual ptrace
access checks: run as the same user as the target process, or grant access via
`CAP_SYS_PTRACE` or a permissive `kernel.yama.ptrace_scope` setting on
Yama-hardened systems.

### 1. Discover candidate map signatures

Choose a scene whose map identifier and approximate X coordinate are known:

```console
python python/find_stable_signature.py --process Ryujinx.exe --map-string t1_ev001 --x-min 1976 --x-max 1985
```

The defaults follow this memory layout:

```text
signature address + 8   -> null-terminated map identifier
map string address + 32 -> X, Y, Z (three little-endian float32 values)
```

The tool finds map-string occurrences, checks that all three coordinates are
readable and finite, filters by X range, and prints the preceding eight bytes.
Use `--coord-offset` or `--signature-size` for another layout. A result is only
a **candidate**, not proof of stability or uniqueness. Repeat discovery and
known-signature scans across restarts, scenes, game versions, and platforms.
Confirm that values change with the player, not a copied or stale buffer.

### 2. Scan a discovered signature

```console
python python/aob_scan.py --pattern "B0 6C 60 0C 00 00 00 00"
python python/aob_scan.py --pattern "B0 6C 60 0C 00 00 00 00" --all
python python/aob_scan.py --pattern "B0 6C 60 0C 00 00 00 00" --monitor
python python/aob_scan.py --scan-string t1_ev001 --monitor
python python/aob_scan.py --scan-quests --all
```

The map bytes above are only an example, **not a universal
signature**. Signatures are specific to your emulator build, game
version, and platform: supply and validate the signature for your own setup.
Quest patterns are reference examples; the scanner reports addresses only and
does not infer quest-state offsets.

A pattern consists of two-digit hex bytes with optional `?` / `??` whole-byte
wildcards. The default is a finite scan, stopping at the first match. `--all`
reports every match. `--monitor` is an explicit diagnostic mode and requires
Ctrl+C to stop. `--scan-quests` scans immediately, rather than waiting for a
map monitor loop to end. Addresses are process-lifetime values, not persistent
identifiers.

Common options: `--pid`, `--min-address 0x...`, `--timeout 300` (`0` disables),
`--include-private`. The Windows filter matches committed `PAGE_READWRITE` /
`MEM_MAPPED` regions, with private regions as opt-in. On Linux the scanner
inspects every readable/writable mapping (matching the C# Linux scanner), and
`--include-private` has no effect. Reads use 1 MiB chunks with pattern overlap;
oversized mappings are not silently skipped. Unreadable portions can still
cause missed matches. Timeouts are cooperative between reads and matches, not a
hard cancellation deadline.

## C#: embedded evaluator scanner

The C# scanner searches the **current process**, not an external PID. Embed it
in the emulator/evaluator process that owns the target memory. Running it in an
unrelated console process will not find the emulator's game-state variables.
Requires a 64-bit .NET 8+ host with unsafe code enabled. There are no NuGet
dependencies.

```console
dotnet build csharp/PokeGym.Scanner.csproj -c Release
```

Reference that project from your evaluator, or include `AobScanner.cs` directly:

```csharp
IntPtr address = AobScanner.Scan(signature, minAddress: 0);
if (address == IntPtr.Zero)
{
    // Treat a missing signature or timeout as unavailable evaluation state.
}
```

`Scan` returns the first match or `IntPtr.Zero` on no match/timeout. Invalid
input throws. It uses a 60-second cooperative scan timeout. Region enumeration
and OS operations can take additional time. Windows scans committed read/write
mapped regions via `VirtualQuery`. Linux enumerates writable mappings from
`/proc/self/maps`, filters resident pages using `mincore` (assuming 4096-byte
pages), sorts smaller ranges first, and reads `/proc/self/mem`.

Linux environment variables:

- `RYU_AOBSCAN_VERBOSE=1`: diagnostic output.
- `RYU_AOBSCAN_SKIP_SIZE_MB`: skip mappings above the supplied size; unset means
  no size skip. This option can cause missed matches.
- `RYU_AOBSCAN_LINUX_MODE=mem`: default, read via `/proc/self/mem`.
- `RYU_AOBSCAN_LINUX_MODE=pointer` or `both`: optional legacy direct-pointer
  paths. These can fault if mappings change; managed exception handling cannot
  guarantee recovery from invalid native memory accesses. Prefer the default
  `mem` path.

The Windows path also directly dereferences in-process memory. Scanning a
changing address space is not an atomic snapshot and has the same native-memory
caveat.

## Validation

Signatures and offsets are tied to a specific emulator build, game version, and
platform, and no universal signature exists. Before relying on a signature in an
evaluator, validate it with controlled checks: confirm it survives restarts and
scene changes, is unique in the scanned regions, and tracks live game state
rather than a copied or stale buffer.

## License

See `LICENSE.txt` at the repository root for the project's license notice.
