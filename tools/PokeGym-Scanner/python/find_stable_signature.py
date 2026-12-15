"""
Discover candidate signatures from a known map string and coordinate range.
"""

import argparse
import time

from scanner import ProcessMemory, add_process_arguments, scan_arguments, valid_coordinates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_process_arguments(parser)
    parser.add_argument("--map-string", required=True, help="Known map identifier in the current scene.")
    parser.add_argument("--coord-offset", type=int, default=32, help="Coordinates relative to the map string.")
    parser.add_argument("--signature-size", type=int, default=8, help="Bytes immediately before the map string.")
    parser.add_argument("--x-min", type=float, required=True)
    parser.add_argument("--x-max", type=float, required=True)
    args = parser.parse_args()
    if not args.map_string or args.signature_size < 1 or not args.x_min <= args.x_max:
        parser.error("Provide a nonempty map string, a positive signature size and an ordered X range.")
    try:
        options = scan_arguments(args)
        started = time.monotonic()
        count = 0
        with ProcessMemory(args.process, args.pid) as memory:
            # Include a null terminator to avoid matching longer map identifiers.
            pattern = list(args.map_string.encode("utf-8") + b"\0")
            for address in memory.scan(pattern, **options):
                signature_address = address - args.signature_size
                if signature_address < 0:
                    continue
                coordinates = memory.coordinates(address + args.coord_offset)
                if not valid_coordinates(coordinates, args.x_min, args.x_max):
                    continue
                signature = memory.read(signature_address, args.signature_size)
                if len(signature) != args.signature_size:
                    continue
                count += 1
                print(f"[Candidate {count}] Signature address: 0x{signature_address:X}")
                print(f"  Map address: 0x{address:X}; coordinates: {coordinates}")
                print(f"  Signature: {signature.hex(' ').upper()}")
        print(f"Found {count} candidates in {time.monotonic() - started:.2f}s.")
        return 0
    except (OSError, ValueError) as error:
        print(f"[Error] {error}")
        return 1
    except KeyboardInterrupt:
        print("\nSearch interrupted.")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
