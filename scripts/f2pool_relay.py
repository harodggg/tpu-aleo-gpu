#!/usr/bin/env python3
"""Simple local TCP relay to F2Pool for GPU hosts whose outbound IP is blocked.
Listens on 127.0.0.1:PORT (default 14420) and forwards raw TCP to aleo.f2pool.com:4420.
TLS remains end-to-end between the miner host and F2Pool."""
import argparse, socket, socketserver, threading, time

def pipe(a, b):
    try:
        while True:
            data = a.recv(65536)
            if not data:
                break
            b.sendall(data)
    except Exception:
        pass
    try:
        b.shutdown(socket.SHUT_WR)
    except Exception:
        pass

class Handler(socketserver.BaseRequestHandler):
    def handle(self):
        try:
            up = socket.create_connection(("aleo.f2pool.com", 4420), timeout=15)
            up.settimeout(None)
        except Exception as e:
            print(time.strftime("%H:%M:%S"), "upstream connect failed:", e, flush=True)
            return
        print(time.strftime("%H:%M:%S"), "relay connection from", self.client_address, flush=True)
        t = threading.Thread(target=pipe, args=(up, self.request), daemon=True)
        t.start()
        pipe(self.request, up)
        t.join(timeout=3)
        try: up.close()
        except Exception: pass
        print(time.strftime("%H:%M:%S"), "relay connection closed", flush=True)

class Server(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=14420)
    args = ap.parse_args()
    srv = Server(("127.0.0.1", args.port), Handler)
    print("relay listening on 127.0.0.1:%d -> aleo.f2pool.com:4420" % args.port, flush=True)
    srv.serve_forever()

if __name__ == "__main__":
    main()
