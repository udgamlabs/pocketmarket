# PocketMarket in the browser

The demo from [udgamlabs.com/models/pocketmarket](https://udgamlabs.com/models/pocketmarket) and the
[Hugging Face Space](https://huggingface.co/spaces/udgamlabs/PocketMarket): plain HTML, CSS and JavaScript with
onnxruntime-web, no build step.

```bash
python3 -m http.server 8000 -d web   # then open http://localhost:8000
```

It loads the two ONNX files from Hugging Face first (so downloads are counted there) and falls back to `models/`.
`anchors.json` holds the saved market states. Runs on WebGPU where available, otherwise WebAssembly.
