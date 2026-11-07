"""The offline guard in tests/conftest.py blocks real connections and honours `@pytest.mark.network`.

Uses a listener on 127.0.0.1 only, so nothing here leaves the machine.
"""
import socket

import pytest


def _listener():
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    return srv


def test_real_tcp_connect_is_blocked():
    srv = _listener()
    try:
        port = srv.getsockname()[1]
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as client:
            with pytest.raises(RuntimeError, match="real network connection"):
                client.connect(("127.0.0.1", port))
    finally:
        srv.close()


@pytest.mark.network
def test_network_marker_opts_out():
    srv = _listener()
    try:
        port = srv.getsockname()[1]
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as client:
            client.connect(("127.0.0.1", port))
    finally:
        srv.close()
