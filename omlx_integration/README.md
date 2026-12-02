# oMLX Integration (`inkling-memt` External Engine)

Run **Inkling-2-Mini + MemT (Phase 4 Reflective Sleep)** directly inside [**oMLX**](https://github.com/jundot/omlx) using oMLX's native `external_engine` architecture (the same mechanism oMLX uses for `Splash`).

## What This Adds to oMLX

- **`omlx/engine/memt.py`** (`InklingMemTEngine(BaseEngine)`):
  - Automatically detects `inkling-memt-server` on `PATH` (or falls back to `uvx --from git+https://github.com/tak633b/inkling2-mini-memt inkling-memt-server`).
  - Launches `inkling-memt-server` on a loopback port pointing directly at oMLX's already-downloaded `Inkling-2-Mini` model folder (zero duplicate base weights!).
  - Streams OpenAI SSE (`reasoning_content`, `content`, `tool_calls`, `usage`) back through oMLX's OpenAI / Anthropic / Responses APIs, Admin Dashboard, and client integrations (`pi`, Claude Desktop, Codex, OpenCode, OpenClaw).
  - Persists the `12.58 MB` MemT state under `<omlx_base_path>/memt/<model_id>.safetensors`, preserving memory & Sleep Reflections across oMLX model swaps and restarts.
  - Reports live physical memory footprint (`get_phys_footprint`) and cleanly stops the process group when unloading or switching models.
- **`omlx/engine/splash.py`**, **`omlx/engine_pool.py`**, **`omlx/admin/routes.py`**:
  - Registers `"inkling-memt": "Inkling MemT"` in `EXTERNAL_ENGINES` (keeping `"splash"` first so GGUF fallback is untouched).
  - Surfaces **Inkling MemT** in the oMLX Admin UI model settings dropdown for any `inkling2` / `inkling2_loop` model.
- **`tests/test_memt_engine.py`**:
  - Unit tests covering model compatibility checks, loopback command construction, SSE reasoning/text/tool streaming, and `/v1/memt/*` status/sleep forwarding.

## How to Apply to `jundot/omlx`

```bash
git clone https://github.com/jundot/omlx.git
cd omlx
git apply /path/to/inkling2-mini-memt/omlx_integration/omlx-memt.patch
```

Then in oMLX Admin UI (or `model_settings.json`), open your `Inkling-2-Mini-oQ3e-mtp` model settings and set:

```json
{
  "external_engine": "inkling-memt"
}
```

> **Tip**: Install `inkling-memt-server` once for instant startup inside oMLX:
> ```bash
> uv tool install git+https://github.com/tak633b/inkling2-mini-memt
> ```
