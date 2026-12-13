# Apple Silicon writer selection

Use `mlx-vlm==0.8.4` with `mlx-community/gemma-4-12B-it-4bit`. The [Mac configuration](../scripts/mac_writer.env) sets the server package, model and loopback URL. The catalog can still discover a different writer via `GET /v1/models`. No MLX import is needed in the catalog. This is a source and template check on Linux. Model loading, memory use and generation on Apple Silicon still require the Mac smoke run.

## Model files

The [Hub metadata](https://huggingface.co/api/models/mlx-community/gemma-4-12B-it-4bit) returned revision `73bcf09092aa277861d5a191b989b666f7f32e8f` when checked.

- [config.json](https://huggingface.co/mlx-community/gemma-4-12B-it-4bit/resolve/main/config.json) lines 3, 42–47 and 154–172 identify `Gemma4UnifiedForConditionalGeneration`, `"model_type": "gemma4_unified"`, `"bits": 4` and a vision configuration. The distinction from plain Gemma 4 matters for dispatch.
- [tokenizer_config.json](https://huggingface.co/mlx-community/gemma-4-12B-it-4bit/resolve/main/tokenizer_config.json) lines 19 and 93 give `"image_token": "<|image|>"` and `GemmaTokenizer`.
- [chat_template.jinja](https://huggingface.co/mlx-community/gemma-4-12B-it-4bit/resolve/main/chat_template.jinja) lines 179–186, 331–333 and 356–362 handle the system message, image placeholders and generation prefix. With `enable_thinking` true it inserts `<|think|>`. False closes an empty thought channel. A local render of both branches below produced the image marker in both cases. The server translates the wire format into template parts.

## Released server code

Both wheels provide their named console entry point and the following invocations. Run only the selected server.

| Release | Command | Evidence inside the downloaded wheel |
| --- | --- | --- |
| [mlx-vlm 0.8.4](https://pypi.org/project/mlx-vlm/0.8.4/#files) | `python -m mlx_vlm.server --model mlx-community/gemma-4-12B-it-4bit --host 127.0.0.1 --port 8080` | `server/__main__.py`, `server/cli.py:41–62`. Preload runs in the background. `server/app.py:134–148,1297–1340` lists cached and loaded IDs at `/v1/models`. Wait for the requested ID with `loaded=true`. |
| [mlx-lm 0.32.2](https://pypi.org/project/mlx-lm/0.32.2/#files) | `python -m mlx_lm.server --model mlx-community/gemma-4-12B-it-4bit --host 127.0.0.1 --port 8080` | Text path only for this model. `utils.py:59` maps `"gemma4_unified": "gemma4"`. `models/gemma4.py:56–70` skips `vision_embedder` and audio. `processors/__init__.py:10–21` registers only Muse Spark. `server.py:225–233,640–654,1245,1791,1925–1941` gates images on that processor, merges template kwargs and exposes both OpenAI routes. |

In the VLM wheel, `models/gemma4_unified/config.py:90` selects the exact architecture and `gemma4_unified.py:77–83` constructs `VisionEmbedder`. `server/openai.py:374,2164–2165` handles `POST /v1/chat/completions` and reads `item["image_url"]["url"]`. `utils.py:1443` accepts inline image data. `prompt_utils.py:94` maps the unified model to image and text parts.

Keep the existing `chat_template_kwargs.enable_thinking=false`. The VLM request validator in `server/schemas.py:344–350,824,956,996` promotes the nested flag unless an explicit top-level flag is present. `server/request_normalization.py:201–225` honors that flag and accepts `max_tokens`. No model-name special case is necessary. Other OpenAI-compatible servers must tolerate this extension.

## Reproduce the inspection

```bash
mkdir -p /tmp/forja-mlx
cd /tmp/forja-mlx
for f in config.json tokenizer_config.json chat_template.jinja; do
  curl -fsSL --retry 2 --max-time 40 -o "$f" "https://huggingface.co/mlx-community/gemma-4-12B-it-4bit/resolve/main/$f"
done
curl -fsSL https://huggingface.co/api/models/mlx-community/gemma-4-12B-it-4bit -o meta.json
python3 -c 'import json;print(json.load(open("meta.json"))["sha"])'
for pkg in mlx-lm mlx-vlm; do curl -fsSL https://pypi.org/pypi/$pkg/json -o "$pkg.json"; done
python3 -c 'import json;print([json.load(open(f+".json"))["info"]["version"] for f in ["mlx-lm","mlx-vlm"]])'
pip download --no-deps --disable-pip-version-check --dest . mlx-lm mlx-vlm
for f in *.whl; do unzip -q -o "$f"; done
sha256sum *.whl config.json tokenizer_config.json chat_template.jinja
grep -nE 'think|image|generation_prompt|role.*system' chat_template.jinja
grep -nE 'chat_template_kwargs|image_url|/v1/(models|chat/completions)|--model"|--port"|--host"' mlx_lm/server.py
grep -nE 'chat_template_kwargs|enable_thinking|image_url|/v1/models|/v1/chat/completions' mlx_vlm/server/{cli,app,openai,schemas,request_normalization}.py
cd -
.venv/bin/python - <<'PY'
from pathlib import Path
from jinja2 import Environment
t = Environment().from_string(Path("/tmp/forja-mlx/chat_template.jinja").read_text())
messages = [{"role":"system","content":"cite"}, {"role":"user","content":[
    {"type":"text","text":"look"}, {"type":"image"}]}]
for flag in (False, True):
    print(repr(t.render(messages=messages, bos_token="<bos>", add_generation_prompt=True,
                        enable_thinking=flag)))
PY
```
