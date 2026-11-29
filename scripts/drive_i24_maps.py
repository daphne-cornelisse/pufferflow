"""Adapt full-length utils/i24.py JSON tracks to the drive_port simulator layout."""
import argparse
import json
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.common import write_log_binary


def repack(source, dest, scenario, focal_index, focal_id):
    data = memoryview(source.read_bytes())
    actors, roads = struct.unpack_from("<ii", data)
    if not 0 <= focal_index < actors:
        raise ValueError(f"Invalid focal index in {source}")
    cursor = 8
    with dest.open("xb") as out:
        out.write(struct.pack("<16siiii", scenario.encode("ascii"), focal_index, 0, actors, roads))
        for i in range(actors + roads):
            kind, n = struct.unpack_from("<ii", data, cursor)
            cursor += 8
            actor = i < actors
            if n < 1 or (actor and kind not in (1, 2, 3, 4)) or (not actor and kind < 5):
                raise ValueError(f"Invalid compact map record in {source}")
            # drive_port models trucks with the vehicle bicycle and their logged length.
            port_kind = (1 if kind == 4 else kind) if actor else kind - 1
            out.write(struct.pack("<iiii", 0, port_kind, focal_id if i == focal_index else i, n))
            size = n * (8 if actor else 3) * 4
            out.write(data[cursor:cursor + size])
            cursor += size
            if actor:
                # The port loader also expects five arrays of cached expert labels.
                # Offline replay derives labels from the logs; leave the caches unused.
                out.write(struct.pack("<f", -1) * (5 * n))
            out.write(data[cursor:cursor + 28])
            cursor += 28
    if cursor != len(data):
        raise ValueError(f"Wrong map format or incomplete records in {source}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="directory produced by utils/i24.py")
    parser.add_argument("output", type=Path, help="new directory for full-length port maps")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((args.dataset / "manifest.json").read_text())
    files = manifest["files"]
    tracks = manifest["selected_sdcs"]
    if len(files) != len(tracks) or manifest["sample_hz"] != 10:
        raise ValueError("Expected one focal vehicle per 10 Hz scenario")
    seen = set()
    with TemporaryDirectory(dir=args.output.parent) as temp:
        out = Path(temp) / "maps"
        out.mkdir()
        with (out / "i24.tsv").open("w") as index:
            for i, (filename, track) in enumerate(zip(files, tracks)):
                scene, vehicle = track["scene"], track["id"]
                if (scene, vehicle) in seen:
                    raise ValueError("Repeated source vehicle")
                seen.add((scene, vehicle))
                name = f"map_{i:03}.bin"
                scenario = Path(filename).stem
                source = json.loads((args.dataset / filename).read_text())
                meta = source["metadata"]
                focal = meta["sdc_track_index"]
                if (source["scenario_id"] != scenario or meta["source_scene"] != scene
                        or meta["source_sdc_id"] != vehicle or int(source["objects"][focal]["id"]) != vehicle
                        or meta["frame_interval_micros"] != 100000):
                    raise ValueError(f"Source manifest mismatch for {scenario}")
                compact = Path(temp) / "scenario.bin"
                write_log_binary(source, compact)
                repack(compact, out / name, scenario, focal, vehicle)
                print(scenario, scene, vehicle, sep="\t", file=index)
        out.rename(args.output)


if __name__ == "__main__":
    main()
