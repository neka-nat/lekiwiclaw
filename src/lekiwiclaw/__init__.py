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
    args = parser.parse_args(argv)

    cfg = CollectorConfig(host=args.host, port=args.port, max_items=args.max_items)
    client = SafeLeKiwiClient(host=cfg.host, port=cfg.port)
    try:
        collector = TrashCollector(client, cfg)
        count = collector.run_loop()
        print(f"Done. Collected {count} item(s).")
    finally:
        client.close(park=True)


if __name__ == "__main__":
    main()
