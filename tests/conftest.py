"""Session-wide guard: tests never open real network connections.

Every test runs with outbound IPv4/IPv6 connects blocked, so a test that reaches a live service
fails loudly instead of flaking on upstream outages (GRI-48). Unix sockets stay usable.

A test that genuinely needs the network opts out with `@pytest.mark.network`. Nothing uses it today.
"""
import socket

import pytest

_INET_FAMILIES = (socket.AF_INET, socket.AF_INET6)


class NetworkBlockedError(RuntimeError):
    pass


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "network: test may open real network connections (opt-out of the offline guard)"
    )


@pytest.fixture(autouse=True)
def _block_network(request, monkeypatch):
    if request.node.get_closest_marker("network"):
        return
    real_connect = socket.socket.connect
    real_connect_ex = socket.socket.connect_ex

    def guarded_connect(self, address):
        if self.family in _INET_FAMILIES:
            raise NetworkBlockedError(f"test attempted a real network connection to {address!r}")
        return real_connect(self, address)

    def guarded_connect_ex(self, address):
        if self.family in _INET_FAMILIES:
            raise NetworkBlockedError(f"test attempted a real network connection to {address!r}")
        return real_connect_ex(self, address)

    monkeypatch.setattr(socket.socket, "connect", guarded_connect)
    monkeypatch.setattr(socket.socket, "connect_ex", guarded_connect_ex)
