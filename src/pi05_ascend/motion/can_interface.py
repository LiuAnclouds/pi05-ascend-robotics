from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess

from pi05_ascend.logger import setup_logger

BITRATE = 1_000_000
_logger = setup_logger(__name__)


def interface_name(value: str) -> str:
    """Validate a Linux SocketCAN interface name."""
    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,14}", value):
        raise argparse.ArgumentTypeError("Use 1-15 letters, digits, underscores, dots or hyphens")
    return value


def run_ip(ip: str, *arguments: str) -> str:
    """Execute iproute2 command cleanly and raise on failure."""
    result = subprocess.run([ip, *arguments], capture_output=True, text=True, check=False)
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or f"ip failed with exit code {result.returncode}")
    return result.stdout


def activate_can(name: str = "can0", source: str | None = None) -> dict:
    """Bring up a physical 1 Mbps SocketCAN interface without touching motor enable."""
    ip = shutil.which("ip")
    if ip is None:
        raise RuntimeError("ip not found; install iproute2 (iproute on openEuler)")
    links = json.loads(run_ip(ip, "-json", "-details", "link", "show"))
    by_name = {link["ifname"]: link for link in links}
    can_links = {
        key: link for key, link in by_name.items() if link.get("linkinfo", {}).get("info_kind") == "can"
    }
    if not can_links:
        raise RuntimeError("No CAN interface found; check the USB-CAN connection")
    if name in by_name and name not in can_links:
        raise RuntimeError(f"Interface name {name} is occupied by a non-CAN device")
    if source:
        if source not in can_links:
            raise RuntimeError(f"Source CAN interface {source} not found; available: {', '.join(can_links)}")
        if name != source and name in by_name:
            raise RuntimeError(f"Target name {name} is occupied; cannot rename {source}")
    elif name in can_links:
        source = name
    elif len(can_links) == 1:
        source = next(iter(can_links))
    else:
        raise RuntimeError(f"Multiple CAN interfaces: {', '.join(can_links)}; select one with --source")

    link = can_links[source]
    data = link["linkinfo"].get("info_data", {})
    bitrate = data.get("bittiming", {}).get("bitrate")
    ready = (
        source == name
        and "UP" in link.get("flags", [])
        and bitrate == BITRATE
        and data.get("state") != "BUS-OFF"
    )
    _logger.info("Target interface: %s", source if source == name else f"{source} -> {name}")
    if ready:
        _logger.info("Interface %s already UP at 1 Mbps", name)
    else:
        if os.geteuid() != 0:
            raise RuntimeError("CAN configuration requires root; run as root or use sudo")
        if "UP" in link.get("flags", []):
            run_ip(ip, "link", "set", "dev", source, "down")
        if source != name:
            run_ip(ip, "link", "set", "dev", source, "name", name)
        run_ip(ip, "link", "set", "dev", name, "type", "can", "bitrate", str(BITRATE))
        run_ip(ip, "link", "set", "dev", name, "up")

    active = json.loads(run_ip(ip, "-json", "-details", "link", "show", "dev", name))[0]
    info = active.get("linkinfo", {}).get("info_data", {})
    if "UP" not in active.get("flags", []) or info.get("bittiming", {}).get("bitrate") != BITRATE:
        raise RuntimeError(f"{name} did not come UP at 1 Mbps")
    if info.get("state") == "BUS-OFF":
        raise RuntimeError(f"{name} is BUS-OFF; check arm power and CAN wiring")
    return active


def main() -> None:
    """CLI entry point for native SocketCAN setup."""
    parser = argparse.ArgumentParser(
        description="Activate Piper CAN at 1 Mbps without enabling motors.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "name",
        nargs="?",
        default="can0",
        type=interface_name,
        help="Target interface name",
    )
    parser.add_argument(
        "--source",
        type=interface_name,
        help="Existing CAN interface to rename when multiple adapters exist",
    )
    args = parser.parse_args()
    try:
        active = activate_can(args.name, args.source)
    except (RuntimeError, OSError) as error:
        _logger.error("CAN activation failed: %s", error)
        raise SystemExit(1) from None
    info = active["linkinfo"]["info_data"]
    _logger.info(
        "CAN ready: dev=%s bitrate=1000000 state=%s (motion disabled)",
        args.name,
        info.get("state", "UNKNOWN"),
    )
    if args.name != "can0":
        _logger.info("Set robot.can_interface: %s in config/config.yaml", args.name)


if __name__ == "__main__":
    main()
