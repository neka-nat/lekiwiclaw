"""lekiwiclaw CLI for continuous LeKiwi trash collection."""

from __future__ import annotations

import argparse

from lekiwiclaw.collector import CollectorConfig, TrashCollector
from lekiwiclaw.robot import SafeLeKiwiClient


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="lekiwiclaw",
        description="Continuously search for tissue trash and drop it into a box.",
    )
    parser.add_argument("--host", default="192.168.3.73", help="LeKiwi Zenoh host IP")
    parser.add_argument("--port", type=int, default=7447, help="LeKiwi Zenoh port")
    parser.add_argument(
        "--max-items", type=int, default=5, help="Maximum tissues to collect"
    )
    parser.add_argument(
        "--jev",
        action="store_true",
        help="Use Visual Jev (typesafe-sdk) for target detection",
    )
    parser.add_argument(
        "--target",
        default="crumpled white tissue",
        help="Target object description for Visual Jev (e.g. 'black sock')",
    )
    parser.add_argument(
        "--container",
        default="open cardboard box",
        help="Drop container description for Visual Jev (e.g. 'open cardboard box')",
    )
    parser.add_argument(
        "--rerun",
        action="store_true",
        help="Spawn Rerun viewer to visualize cameras, joint states, and 3D pose",
    )
    parser.add_argument(
        "--rerun-save",
        default=None,
        help="Optional .rrd file path to record Rerun telemetry",
    )
    args = parser.parse_args(argv)

    debugger = None
    if args.rerun or args.rerun_save:
        from lekiwiclaw.rerun_logger import RerunDebugger

        debugger = RerunDebugger(
            spawn=args.rerun,
            save_path=args.rerun_save,
        )

    cfg = CollectorConfig(host=args.host, port=args.port, max_items=args.max_items)
    client = SafeLeKiwiClient(host=cfg.host, port=cfg.port, debugger=debugger)
    jev = None
    try:
        if args.jev:
            from lekiwiclaw.jev_vision import JevDetector

            jev = JevDetector(target=args.target, container=args.container)
            collector = TrashCollector(
                client,
                cfg,
                target_base_detector=jev.detect_target_base,
                target_arm_detector=jev.detect_target_arm,
                container_base_detector=jev.detect_container_base,
                grasp_verifier=jev.verify_grasped,
                target_label=args.target,
                container_label=args.container,
            )
        else:
            collector = TrashCollector(client, cfg)
        count = collector.run_loop()
        print(f"Done. Collected {count} item(s).")
    finally:
        if jev is not None:
            jev.close()
        client.close(park=True)


if __name__ == "__main__":
    main()
