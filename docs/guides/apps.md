# Build an app

An app is a notebook that [Voici](https://github.com/voila-dashboards/voici) renders as a page: the code is hidden, the widgets are shown, and the kernel runs in the browser, as in the Lab sites. lmLite has two, in the `apps/` directory:

- **`camera-objects`**: the camera shows its picture; **Take a shot** finds the objects in it with `detr-resnet-50` (43 MB) and shows them, with **Retry** to go back to the camera.
- **`speak-french`**: **Record** an English sentence, **Stop**, and the browser transcribes it (`whisper-tiny.en`), translates it (`opus-mt-en-fr`) and says the translation in French (`mms-tts-fra`, non-commercial licence), with **Retry** for the next one.

They are published at `https://decitre.github.io/lmlite/apps/voici/render/camera-objects.html` and `.../speak-french.html`.

`camera-objects` is also a Hugging Face Static Space, `https://huggingface.co/spaces/decitre/lmlite-camera-objects` (direct URL: `https://decitre-lmlite-camera-objects.static.hf.space/`). The Space sends the COOP, COEP and CORP headers, which GitHub Pages cannot, so the page is cross-origin isolated and WebAssembly can use several threads. It runs in the browser, as on GitHub Pages: the photo never leaves the page, and the model (`Xenova/detr-resnet-50`, Apache-2.0) is downloaded from the Hugging Face Hub by the visitor's browser. The speech app has a Space of its own (below). Tested in headless Chromium on a Mac, on the Space page and on the direct URL, with a fake camera: the app loads, takes the photo and finds the objects in 0.6 s against 1.9 s on GitHub Pages, and the frame is isolated. On phones and tablets, from the Debug box (one owner's runs, one or two photos each): a Galaxy S20 FE in Chrome was isolated with 8 cores and took 2.84 s per photo on average (6 photos), against 8.95 s on GitHub Pages (3 photos): 3.15x; a Galaxy Tab S10 Lite took 2.0 to 2.1 s on WASM; an iPad (A16) ran on WebGPU in Safari, Chrome and a third browser in 2.9 to 4.1 s, isolated, with 4 cores. Not tested: the microphone, a stock Firefox on a Mac, Safari on a Mac. How the folder is made and the settings it needs are in [DEVELOPMENT.md](../DEVELOPMENT.md#the-camera-app-as-a-hugging-face-space-pilot-86).

`speak-french` is a Static Space too, `https://huggingface.co/spaces/decitre/lmlite-speak-french` (direct URL: `https://decitre-lmlite-speak-french.static.hf.space/`), with the same headers. Its French voice, Meta's MMS-TTS, is licensed CC-BY-NC-4.0 (non-commercial use only, with attribution), and the Space README says so; the models are not bundled, and the visitor's browser downloads them from the Hub. It was tested on the live Space in headless Chromium with a fake microphone, on the direct URL and in the Space page's frame: isolated, the recording is transcribed and translated, and the voice plays. Not tested: a real microphone, other browsers, and phones.

## Build them

`scripts/lite-build.sh` builds the apps as a site of their own, `workspace/public/apps`, with a xeus-python kernel and `jl-forge`. They are not part of the Lab site because `voici-core` holds `jupyterlite-core` at 0.7, and the Lab sites use 0.8 (see jl-forge's [Voici guide](https://github.com/decitre/jl-forge/blob/main/docs/VOICI.md)). To build only the apps while you work on one:

```bash
LITE_SITES=voici bash scripts/lite-build.sh
```

The `voici-smoke` task opens both apps in Chromium with a fake camera and a fake microphone and goes through the buttons.

## Write one

A notebook in `apps/` is a Markdown cell for the title and the instructions, and a code cell that builds the widgets. The pattern of both apps is one button, top left, whose label follows the state (`Take a shot`, `Retry`; `Record`, `Stop`, `Working...`, `Retry`):

- **The widgets in app mode.** `CameraCapture(controls=False, autostart=True, show_photo=False)` shows only the live picture and starts it; `camera.take()` takes the photo, and `camera.switch()` goes round the cameras of the device (`camera.device` names the one in use). `AudioRecorder(controls=False)` shows only a status line; `recorder.record()` and `recorder.stop()` drive it, and its `raw` trait is the Raw input box. The `running` trait of the camera and the `active` trait of the recorder say when the picture plays and when the microphone records, so the button can follow them.
- **No progress bars.** `quiet=True` in `pipeline(...)` shows no progress bar and no loading messages, which would appear under the app.
- **Show results with `widgets.Image` and `widgets.HTML`.** On xeus-python in Voici, an `Output` widget stays empty when it is written from a callback ([voici#127](https://github.com/voila-dashboards/voici/issues/127)).
- **A smaller input for detection.** `camera-objects` loads DETR with `image_size=480`, the size of the photo, instead of the model's 800 pixels on the shorter side, which would scale a 640 x 480 photo up first. On WASM in Chromium that took 2.0 s for the two-cats photo instead of 5.6 s, with the same objects found (the second remote at 0.97 instead of 1.00). On a Galaxy S20 FE on WASM a photo took about 25.7 s at the default and 8.9 s in Chrome (9.4 s in Firefox) with the option, on different scenes, one photo each, so that ratio is approximate. See [`image_size`](../reference/parameters.md#pipeline-on-images-image-size).
- **One model at a time on a phone.** `speak-french` loads each pipeline when it needs it and disposes it as soon as it has answered, so three models are never in memory together.
- **A browser can refuse to autoplay audio**, so the voice has controls to tap.
