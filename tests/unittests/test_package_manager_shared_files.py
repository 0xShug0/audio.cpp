"""Exercise shared-file manifests through both model manager CLIs."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = Path(__file__).resolve().parents[2]
F32 = "auk_base_f32"
F16 = "auk_base_f16"
SHARED = "config/auk-base.yaml"
SPEC = json.loads((ROOT / "model_specs/auk.json").read_text())
PACKAGES = {package["id"]: package for package in SPEC["packages"]}
FILES = set(PACKAGES[F32]["files"]) | set(PACKAGES[F16]["files"])


def etag(payload):
    return hashlib.sha256(payload).hexdigest()


def main():
    payloads = {name: name.encode() for name in FILES}
    payloads[SHARED] = b"v1"
    downloads = []

    class Handler(BaseHTTPRequestHandler):
        def do_HEAD(self):
            self.respond(False)

        def do_GET(self):
            self.respond(True)

        def respond(self, body):
            name = self.path.split("/resolve/", 1)[-1].split("/", 1)[-1]
            if name not in payloads:
                self.send_error(404)
                return
            payload = payloads[name]
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("ETag", '"' + etag(payload) + '"')
            self.send_header("X-Repo-Commit", "fixture-" + payloads[SHARED].decode())
            self.end_headers()
            if body:
                downloads.append(name)
                self.wfile.write(payload)

        def log_message(self, *_args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server, tempfile.TemporaryDirectory() as temp:
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        endpoint = f"http://127.0.0.1:{server.server_port}"
        env = dict(os.environ, AUDIOCPP_HF_BASE_URL=endpoint, HF_ENDPOINT=endpoint)
        try:
            for name, command, inventory, remove in (
                ("native", [sys.argv[1]], ["info", "{id}", "--remote"], "remove"),
                ("python", [sys.executable, str(ROOT / "tools/model_manager_v2.py")], ["sizes", "{id}"], "uninstall"),
            ):
                models = Path(temp) / name
                target = models / PACKAGES[F32]["target_directory"]

                def run(*args):
                    return subprocess.check_output(
                        [*command, *args, "--models-root", str(models)],
                        cwd=ROOT, env=env, text=True,
                    )

                def state(package):
                    row = json.loads(run(*(arg.format(id=package) for arg in inventory)))[0]
                    assert row["state"] == "ok", row
                    return row["version_state"]

                def manifest(package):
                    return target / f".audiocpp-package-{package}.json"

                def metadata(package, file):
                    return json.loads(manifest(package).read_text())["files"][file]

                payloads[SHARED] = b"v1"
                run("install", F32)
                assert state(F32) == "up_to_date"
                payloads[SHARED] = b"v2"
                downloads.clear()
                run("install", F16)
                assert downloads == ["auk-base-f16.gguf"], downloads
                assert (target / SHARED).read_bytes() == b"v1"
                for package in (F32, F16):
                    assert metadata(package, SHARED)["etag"] == etag(b"v1")
                    assert state(package) == "update_available"

                run(remove, F16)
                assert (target / SHARED).read_bytes() == b"v1"
                # A missing identifier must not be masked by another matching file.
                stored = json.loads(manifest(F32).read_text())
                del stored["files"][SHARED]
                manifest(F32).write_text(json.dumps(stored))
                assert state(F32) == "unknown"
                run("install", F16)
                assert metadata(F16, SHARED)["etag"] == ""
                assert state(F16) == "unknown"

                run("install", F16, "--overwrite")
                assert (target / SHARED).read_bytes() == b"v2"
                for package in (F32, F16):
                    assert metadata(package, SHARED)["etag"] == etag(b"v2")
                    assert state(package) == "up_to_date"
                run(remove, F16)
                assert state(F32) == "up_to_date"
                assert (target / SHARED).read_bytes() == b"v2"
                print(f"{name}: shared-file version checks passed")
        finally:
            server.shutdown()
            worker.join()


if __name__ == "__main__":
    main()
