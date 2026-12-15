"""
Scan a known AOB signature and optionally monitor map/coordinate values.
"""

import argparse
import time

from scanner import ProcessMemory, add_process_arguments, parse_pattern, scan_arguments


# Reference example signatures for quest-state variables; 
# validate or replace them for your own setup. 
QUEST_PATTERNS = {
    "Quest1": "FE 81 6A 49 ?? ?? ?? ?? ?? ?? ?? ?? ?? ?? ?? A6 15",
    "Quest2": "FE 84 6A 49 ?? ?? ?? ?? ?? ?? ?? ?? ?? ?? ?? A6 15",
    "Quest3": "F2 99 E8 73 ?? ?? ?? ?? ?? ?? ?? ?? ?? ?? ?? A6 15",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_process_arguments(parser)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pattern", "--map-sig", help="Hex bytes with optional ? / ?? wildcards.")
    mode.add_argument("--scan-string", help="Scan a null-terminated UTF-8 string.")
    mode.add_argument("--scan-quests", action="store_true", help="Scan the three reference quest patterns.")
    parser.add_argument("--monitor", action="store_true", help="Monitor the first map/string match until Ctrl+C.")
    parser.add_argument("--string-offset", type=int, default=8, help="Map string relative to signature address.")
    parser.add_argument("--coord-offset", type=int, default=32, help="Coordinates relative to map string address.")
    parser.add_argument("--interval", type=float, default=1.0)
    parser.add_argument("--all", action="store_true", help="Report all matches instead of stopping at the first.")
    args = parser.parse_args()
    if not args.interval > 0 or args.interval == float('inf'):
        parser.error("--interval must be finite and positive.")
    if args.monitor and (args.scan_quests or args.all):
        parser.error("--monitor cannot be combined with --scan-quests or --all.")
    try:
        options = scan_arguments(args)
        if args.scan_quests:
            patterns = QUEST_PATTERNS
        elif args.scan_string is not None:
            if not args.scan_string:
                parser.error("--scan-string must not be empty.")
            patterns = {"String": None}
        else:
            patterns = {"Pattern": args.pattern}
        with ProcessMemory(args.process, args.pid) as memory:
            for name, text in patterns.items():
                pattern = (list(args.scan_string.encode('utf-8') + b'\0')
                           if text is None else parse_pattern(text))
                address = None
                for address in memory.scan(pattern, **options):
                    print(f"[{name}] Match: 0x{address:X}")
                    if not args.all:
                        break
                if address is None:
                    print(f"[{name}] No match found.")
                    continue
                if args.monitor:
                    string_address = address if args.scan_string is not None else address + args.string_offset
                    print("[Monitor] Press Ctrl+C to stop.")
                    while True:
                        map_name = memory.read_string(string_address)
                        coordinates = memory.coordinates(string_address + args.coord_offset)
                        print(f"[{time.strftime('%H:%M:%S')}] Map: {map_name!r}; coordinates: {coordinates}")
                        time.sleep(args.interval)
        return 0
    except (OSError, ValueError) as error:
        print(f"[Error] {error}")
        return 1
    except KeyboardInterrupt:
        print("\nStopped by user.")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
