"""
Rebuilds model/model.js (the browser model) from a Keras model (default: Model/efficientnet_adapted_v4_noleak.keras).
Run this only if you retrain the model. From the 'final projek' folder:

    pip install tensorflow tf2onnx onnx onnxconverter-common onnxruntime pillow
    python web_app/tools/export_to_browser.py                      # V4 (default)
    python web_app/tools/export_to_browser.py Model/efficientnet_adapted_v3.keras   # any other model

What it does:
1. Builds a TF function: image (1,224,224,3, raw 0-255) -> probs (1,12) and cam (1,7,7).
   The augmentation layer is skipped (it does nothing at inference time).
2. Grad-CAM is computed inside the graph with a closed-form gradient. The head is
   GAP -> Dropout -> Dense(softmax), so d p_c / d A[i,j,k] = p_c * (W[k,c] - sum_j p_j W[k,j]) / 49,
   the same at every cell. That gives exactly the pooled gradients gradcam.py computes with GradientTape.
3. Freezes it, converts to ONNX (opset 17), stores weights as float16 (8 MB instead of 16 MB;
   probabilities change by < 0.5 percentage points) and base64-embeds it in model/model.js,
   so index.html also works when opened by double-click (file://).
"""
import base64, os, sys
import numpy as np, tensorflow as tf, keras, tf2onnx, onnx, onnxruntime as ort
from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2
from onnxconverter_common import float16

HERE = os.path.dirname(os.path.abspath(__file__))
KERAS = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "..", "Model", "efficientnet_adapted_v4_noleak.keras")
TAG = os.path.splitext(os.path.basename(KERAS))[0]
OUT_JS = os.path.join(HERE, "..", "model", "model.js")
TMP = os.path.join(HERE, "_tmp.onnx")

model = keras.models.load_model(KERAS, compile=False)
base = model.get_layer("efficientnet_base")
# The pooling layer is unnamed, so Keras numbers it differently per session (v3: ..._1, v4: no suffix).
gap = next(l for l in model.layers if isinstance(l, keras.layers.GlobalAveragePooling2D))
dense = model.get_layer("predictions")
W = tf.constant(dense.get_weights()[0])

@tf.function(input_signature=[tf.TensorSpec([1, 224, 224, 3], tf.float32, name="image")])
def f(x):
    A = base(x, training=False)[0]
    p = dense(gap(A[None]), training=False)[0]
    c = tf.argmax(p)
    g = tf.gather(p, c) * (tf.gather(W, c, axis=1) - tf.linalg.matvec(W, p))
    cam = tf.nn.relu(tf.linalg.matvec(A, g))
    cam = cam / tf.maximum(tf.reduce_max(cam), 1e-12)
    return {"probs": p[None], "cam": cam[None]}

frozen = convert_variables_to_constants_v2(f.get_concrete_function())
tf2onnx.convert.from_graph_def(frozen.graph.as_graph_def(),
                               input_names=[t.name for t in frozen.inputs],
                               output_names=[t.name for t in frozen.outputs],
                               opset=17, output_path=TMP)
m = onnx.load(TMP)
ren = {m.graph.input[0].name: "image"}
for o in m.graph.output:
    ren[o.name] = "probs" if o.type.tensor_type.shape.dim[-1].dim_value == 12 else "cam"
for n in m.graph.node:
    n.input[:] = [ren.get(i, i) for i in n.input]
    n.output[:] = [ren.get(i, i) for i in n.output]
for v in list(m.graph.output) + list(m.graph.input):
    v.name = ren.get(v.name, v.name)
m16 = float16.convert_float_to_float16(m, keep_io_types=True)
onnx.save(m16, TMP)

# Sanity check against Keras
x = np.random.default_rng(0).uniform(0, 255, (1, 224, 224, 3)).astype("float32")
p_onnx = ort.InferenceSession(TMP).run(["probs"], {"image": x})[0]
p_keras = model(x, training=False).numpy()
print("max |p_onnx - p_keras| =", float(np.abs(p_onnx - p_keras).max()))

b64 = base64.b64encode(open(TMP, "rb").read()).decode()
with open(OUT_JS, "w") as fh:
    fh.write(f"/* {TAG} (EfficientNetB0, ONNX, fp16 weights). Outputs: probs [1,12], cam [1,7,7] (Grad-CAM). */\n")
    fh.write('window.LEAF_MODEL_B64="' + b64 + '";\n')
os.remove(TMP)
print("wrote", OUT_JS, f"({os.path.getsize(OUT_JS)/1e6:.1f} MB)")
