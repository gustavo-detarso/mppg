"""Regression: real HTTPResponse/socket lifecycle; only DNS mocked for local fixture."""
import http.client
import socket
import threading
import time
import unittest
from unittest.mock import patch
from app_bundle.scripts.pipeline import safe_bibliographic_http as http


class TestM04DHF01(unittest.TestCase):
    def request(self, headers, body, limit=1024):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
            server.bind(('127.0.0.1', 0))
            server.listen(1)
            server.settimeout(3)
            addr = server.getsockname()
            errors = []
            def serve():
                try:
                    conn, _ = server.accept()
                    with conn:
                        conn.settimeout(3)
                        data = b''
                        while b'\r\n\r\n' not in data:
                            part = conn.recv(4096)
                            if not part:
                                return
                            data += part
                        conn.sendall(b'HTTP/1.1 200 OK\r\n' + headers + b'\r\n\r\n' + body)
                except OSError as exc:
                    errors.append(type(exc).__name__)
            thread = threading.Thread(target=serve, daemon=True)
            thread.start()
            try:
                ep = http.endpoint('http://fixture.example/resource')
                with patch.object(http, '_resolve', return_value=[(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, addr)]):
                    return http._request_once(ep, {}, time.monotonic()+3, limit)[2]
            finally:
                thread.join(4)
                self.assertFalse(thread.is_alive())

    def test_content_length_connection_close(self):
        self.assertEqual(self.request(b'Content-Length: 3\r\nConnection: close', b'abc'), b'abc')

    def test_exact_limit(self):
        self.assertEqual(self.request(b'Content-Length: 3\r\nConnection: close', b'abc', 3), b'abc')

    def test_chunked(self):
        self.assertEqual(self.request(b'Transfer-Encoding: chunked\r\nConnection: close', b'3\r\nabc\r\n0\r\n\r\n'), b'abc')

    def test_close_delimited(self):
        self.assertEqual(self.request(b'Connection: close', b'abc'), b'abc')

    def test_persistent(self):
        self.assertEqual(self.request(b'Content-Length: 3\r\nConnection: keep-alive', b'abc'), b'abc')

    def test_empty(self):
        self.assertEqual(self.request(b'Content-Length: 0\r\nConnection: close', b''), b'')

    def test_truncated(self):
        with self.assertRaisesRegex(http.NetworkPolicyError, 'truncada'):
            self.request(b'Content-Length: 5\r\nConnection: close', b'abc')

    def test_oversize(self):
        with self.assertRaisesRegex(http.NetworkPolicyError, 'limite'):
            self.request(b'Content-Length: 3\r\nConnection: close', b'abc', 2)

    def test_ambiguous(self):
        with self.assertRaisesRegex(http.NetworkPolicyError, 'ambíguo'):
            self.request(b'Content-Length: 3\r\nTransfer-Encoding: chunked\r\nConnection: close', b'abc')

    def test_encoding(self):
        with self.assertRaisesRegex(http.NetworkPolicyError, 'comprimida'):
            self.request(b'Content-Length: 3\r\nContent-Encoding: gzip\r\nConnection: close', b'abc')

    def test_private_addresses_remain_blocked(self):
        for url in ('http://127.0.0.1/', 'http://169.254.169.254/', 'http://[::1]/'):
            with self.subTest(url=url), self.assertRaises(http.NetworkPolicyError):
                http.endpoint(url)

if __name__ == '__main__':
    unittest.main()
