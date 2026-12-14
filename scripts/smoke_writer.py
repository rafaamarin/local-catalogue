"""Dev only. Run a short NASA smoke test against a temporary loopback Qwen writer."""

import json
import os
import threading
from time import perf_counter
from http.server import BaseHTTPRequestHandler, HTTPServer
from smoke import smoke

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"


def main() -> None:
    started = perf_counter()
    torch.manual_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, local_files_only=True, dtype=torch.float32
    ).eval()
    print(MODEL, sum(p.numel() for p in model.parameters()), f"parameters · CPU · load {perf_counter()-started:.3f}s")

    class Writer(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def respond(self, status, body):
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path != "/v1/models":
                return self.respond(404, {})
            self.respond(200, {"data": [{"id": MODEL}]})

        @torch.inference_mode()
        def do_POST(self):
            if self.path != "/v1/chat/completions":
                return self.respond(404, {})
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            messages = request["messages"]
            if not isinstance(messages[-1]["content"], str):
                return self.respond(415, {"error": "text only"})
            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = tokenizer(prompt, return_tensors="pt")
            n = inputs.input_ids.shape[1]
            start = perf_counter()
            result = model.generate(**inputs, do_sample=False, max_new_tokens=request["max_tokens"],
                                    pad_token_id=tokenizer.eos_token_id)[0, n:]
            elapsed = perf_counter() - start
            text = tokenizer.decode(result, skip_special_tokens=True)
            finish = "stop" if result[-1].item() == tokenizer.eos_token_id else "length"
            print(f"Writer · {n} in · {len(result)} out · {finish} · generate {elapsed:.3f}s")
            self.respond(200, {"choices": [{"message": {"role": "assistant", "content": text},
                                            "finish_reason": finish}]})

    with HTTPServer(("127.0.0.1", 0), Writer) as server:
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        os.environ["RAG_LLM_URL"] = f"http://127.0.0.1:{server.server_port}/v1/chat/completions"
        os.environ.pop("RAG_LLM_MODEL", None)
        print("Listening on", os.environ["RAG_LLM_URL"])
        try:
            smoke()
        finally:
            server.shutdown()
            worker.join()
    print("Writer stopped.")


if __name__ == "__main__":
    main()
