"""Exercise first-use and offline model loading through both compiled anno CLIs."""
import argparse
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from threading import Thread

FIXTURE = Path(__file__).resolve().parents[2] / "crates/anno/tests/bughunt7_data/bert_cjk"
MODEL = "anno-tests/bert-cjk"
TEXT = "我在北京工作。"


def hub_handler(requests):
    files = {f"/{MODEL}/resolve/main/{name}": (FIXTURE / name).read_bytes()
             for name in ("model.onnx", "config.json", "tokenizer.json")}

    class Hub(BaseHTTPRequestHandler):
        def serve(self):
            requests.append((self.command, self.path))
            payload = files.get(self.path)
            if payload is None:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("ETag", '"' + hashlib.sha256(payload).hexdigest() + '"')
            self.send_header("X-Repo-Commit", "1" * 40)
            self.end_headers()
            if self.command == "GET":
                self.wfile.write(payload)

        do_HEAD = do_GET = serve

    return Hub


def exercise(online, local, root, endpoint, requests):
    # Isolate user config, credentials, proxy settings and cached models.
    env = {key: os.environ[key] for key in ("PATH", "LD_LIBRARY_PATH", "ORT_DYLIB_PATH")
           if key in os.environ}
    env.update(HOME=str(root), HF_HOME=str(root / "warm"), ANNO_CONFIG_DIR=str(root),
               HF_ENDPOINT=endpoint, BERT_ONNX_MODEL_PATH=MODEL)

    def extract(binary, settings, *, error_terms=None):
        run = subprocess.run([binary, "extract", "--model", "bert-onnx", "--text", TEXT,
                              "--format", "json"], env={**env, **settings}, cwd=root,
                             capture_output=True, text=True, timeout=45)
        if error_terms is not None:
            assert run.returncode != 0, f"Missing weights silently succeeded: {run.stdout}"
            for term in error_terms:
                assert term in run.stderr, (term, run.stderr)
            return
        assert run.returncode == 0, run.stderr
        record = json.loads(run.stdout)
        assert record["provenance"]["runtime_model"] == "bert-onnx"
        assert record["provenance"]["checkpoint"] == MODEL
        return record["entities"]

    entities = extract(online, {})
    assert [(e["text"], e["type"], e["start"], e["end"]) for e in entities] == [
        ("北京", "LOC", 2, 4)]
    assert any(method == "GET" and path.endswith(".onnx") for method, path in requests)
    requests.clear()
    for binary, flags in [(online, {"ANNO_NO_DOWNLOADS": "1"}),
                          (online, {"HF_HUB_OFFLINE": "1"}), (local, {})]:
        assert extract(binary, flags) == entities
        expected = [f"hf download {MODEL}"] if binary == local else [MODEL]
        extract(binary, {**flags, "HF_HOME": str(root / "empty")}, error_terms=expected)
        assert not requests, f"Offline CLI contacted Hub: {requests}"

    for binary in (online, local):
        missing = str(root / "missing-directory")
        extract(binary, {"BERT_ONNX_MODEL_PATH": missing}, error_terms=[missing])
        assert not requests, f"CLI treated a directory as a Hub model: {requests}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("online", type=Path)
    parser.add_argument("local", type=Path)
    args = parser.parse_args()
    requests = []
    with TemporaryDirectory() as root, ThreadingHTTPServer(("127.0.0.1", 0), hub_handler(requests)) as hub:
        thread = Thread(target=hub.serve_forever)
        thread.start()
        try:
            exercise(args.online.resolve(), args.local.resolve(), Path(root),
                     f"http://127.0.0.1:{hub.server_port}", requests)
        finally:
            hub.shutdown()
            thread.join()


if __name__ == "__main__":
    main()
