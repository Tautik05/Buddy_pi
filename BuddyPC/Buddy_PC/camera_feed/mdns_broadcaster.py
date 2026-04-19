"""
mDNS broadcaster for BuddyPC.
Advertises this PC as 'buddypc.local' on the local network.
Import and call start() before running any servers, or run standalone.
"""

import socket
import threading
from zeroconf import ServiceInfo, Zeroconf


_zeroconf: Zeroconf = None
_info: ServiceInfo = None


def get_local_ip() -> str:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        return s.getsockname()[0]
    finally:
        s.close()


def start(service_name: str = "buddypc", port: int = 5000):
    global _zeroconf, _info
    ip = get_local_ip()
    _zeroconf = Zeroconf()
    _info = ServiceInfo(
        "_http._tcp.local.",
        f"{service_name}._http._tcp.local.",
        addresses=[socket.inet_aton(ip)],
        port=port,
        properties={"path": "/video"},
        server=f"{service_name}.local.",
    )
    _zeroconf.register_service(_info)
    print(f"[mDNS] Advertising as {service_name}.local -> {ip}:{port}")


def stop():
    global _zeroconf, _info
    if _zeroconf and _info:
        _zeroconf.unregister_service(_info)
        _zeroconf.close()


if __name__ == "__main__":
    import time
    start()
    print("[mDNS] Running. Press Ctrl+C to stop.")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        stop()
