# Cross-origin isolation (threaded WebAssembly)

ONNX Runtime Web runs wasm on several threads only on a cross-origin isolated page, served with:

```
Cross-Origin-Opener-Policy: same-origin
Cross-Origin-Embedder-Policy: credentialless
```

lmlite does not send them, so the browser runs single-threaded. With them the same models were 2.5 to 3.5x faster (`--isolated`):

| model (fp16) | single thread, long | isolated, long |
|---|---|---|
| all-MiniLM-L6-v2 | 122 ms | 37 ms |
| multilingual-e5-small | 276 ms | 83 ms |
| all-mpnet-base-v2 | 832 ms | 243 ms |

The web server or host sets isolation, not lmlite. Measured on the lmlite 0.11.0 Pyodide site (JupyterLite 0.8.7), all-MiniLM-L6-v2 fp16, long input, in the JupyterLite REPL:

| browser | Pyodide site, no headers | Pyodide, `credentialless` | Pyodide, `require-corp` |
|---|---|---|---|
| Chrome (Chromium) | 129 ms | 50 ms | 50 ms |
| Firefox 159 | 120 ms | 38 ms | 38 ms |
| Safari 26.6.2 | 136 ms | 137 ms (not isolated) | 76 ms |
| WebKit 26.6 (Playwright) | 131 ms | 130 ms (not isolated) | 52 ms |

The xeus-python site, measured the same way (lmlite 0.12.0, jl-forge 0.6.0, xeus-python 0.19.0, pyjs 4.1.0), in Playwright's browsers:

| browser | xeus site, no headers | xeus, `credentialless` | xeus, `require-corp` |
|---|---|---|---|
| Chromium 153 | 140 ms | 57 ms | 54 ms |
| Firefox 155 | 137 ms | 49 ms | 49 ms |
| WebKit 26.6 | 136 ms | 135 ms (not isolated) | 50 ms |

- **Both sites** work isolated in every browser tested, and models still download from the Hub. Safari ignores `credentialless` and stays single-threaded but working, so `credentialless` speeds up Chrome and Firefox without breaking Safari. `require-corp` also isolates Safari (1.8x faster on the Pyodide site) but blocks cross-origin resources served without CORS or a `Cross-Origin-Resource-Policy` header, such as images linked from notebooks.
- **The xeus-python site needs pyjs 4.1.0 or later.** With jl-forge 0.5.0 and earlier (pyjs 3.2.0) the kernel dies on an isolated page (`generic_type: type "XKernel" is already registered!`), fixed in [jupyterlite/xeus#378](https://github.com/jupyterlite/xeus/issues/378). The xeus site was not retested in Safari itself.

Static hosts such as GitHub Pages cannot set headers, and a service worker that adds them would compete with JupyterLite's own. Check that every other cross-origin resource your site loads still works with them.
