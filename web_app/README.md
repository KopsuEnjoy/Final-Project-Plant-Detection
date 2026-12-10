# DaunSehat: web version of the leaf disease classifier

A static web app. The EfficientNetB0 model runs **inside the browser** (ONNX Runtime Web),
so there is no Python server, and photos never leave the phone.

```
web_app/
├── index.html                  the whole app (UI, preprocessing, Grad-CAM overlay)
├── model/model.js              the model (ONNX, fp16 weights, 10.8 MB, base64)
├── model/examples.js           3 example leaves from the held-out PlantDoc test set
└── tools/export_to_browser.py  rebuilds model.js from Model/efficientnet_adapted_v4_noleak.keras
```

## Run it on your laptop

Double-click `index.html`. It needs internet the first time (it loads Tailwind, icons
and ONNX Runtime from a CDN). Upload and the example leaves work. The live camera
button needs HTTPS or localhost, so for the camera on a laptop run:

```
cd web_app
python -m http.server 8000
```

and open http://localhost:8000.

## Get a phone link (pick one)

The camera only works over **https**, which all of these give you for free.

- **Netlify Drop (fastest, no account setup):** go to https://app.netlify.com/drop and drag the
  `web_app` folder onto the page. You get a link like `https://something.netlify.app`.
- **Vercel:** `npm i -g vercel`, then inside `web_app` run `vercel` and accept the defaults.
  Or push `web_app` to GitHub and import it at vercel.com/new (Framework preset: Other).
- **GitHub Pages:** push `web_app` to a repo, Settings → Pages → deploy from branch.

## How it matches the Streamlit app

- Same model, same 12 classes, same 60% confidence threshold, same disclaimer.
- Same preprocessing: the image is resized to 224×224 with **PIL's bicubic filter**,
  re-implemented in JavaScript. The browser's own resize gave a different answer on one
  test leaf, so this matters.
- Same Grad-CAM: computed inside the model graph from the closed-form gradient of the
  softmax head, verified against `gradcam.py`'s GradientTape result (max difference 6e-6).
- Model V4 (`efficientnet_adapted_v4_noleak.keras`, retrained after removing 48 training photos that
  duplicated PlantDoc test photos). Tested on 15 held-out photos (3 app examples, 8 PlantDoc,
  4 Central Java): same top-1 class as Keras on 15/15, probabilities within 0.4 percentage points.
  The 3 examples give the same result in headless Chrome.

## Retraining

If you retrain, put the new model in `Model/` and run
`python web_app/tools/export_to_browser.py Model/<new_model>.keras` from the `final projek` folder
(without an argument it uses `Model/efficientnet_adapted_v4_noleak.keras`).
