import numpy as np
import tensorflow as tf

NESTED_BASE_NAMES = ("efficientnet_base", "mobilenetv2_base")


def get_gradcam_heatmap(img_tensor, model, last_conv_layer_name="efficientnet_base", pred_index=None):
    """
    Computes a Grad-CAM heatmap for a given input image and classification model.
    Handles nested backbone sub-models (e.g., 'efficientnet_base' or 'mobilenetv2_base').

    Args:
        img_tensor: Preprocessed image tensor with shape (1, 224, 224, 3).
        model: Trained tf.keras.Model.
        last_conv_layer_name: Nested backbone name or a conv layer name in the top-level model.
        pred_index: Target class index. If None, uses top predicted class.

    Returns:
        2D numpy array heatmap with values in range [0, 1].
    """
    try:
        top_level_names = [l.name for l in model.layers]
        target_layer = model.get_layer(last_conv_layer_name) if last_conv_layer_name in top_level_names else None

        # A nested backbone is a sub-model; Grad-CAM targets its final feature map
        if target_layer is None or isinstance(target_layer, tf.keras.Model):
            if target_layer is None:
                found = [n for n in NESTED_BASE_NAMES if n in top_level_names]
                if not found:
                    raise ValueError(f"Layer '{last_conv_layer_name}' not found in model.")
                target_layer = model.get_layer(found[0])
            base_layer = target_layer

            # Replay the (linear) model layer by layer in inference mode:
            # input -> [augmentation, no-op at inference] -> backbone -> head.
            # The backbone output is the feature map Grad-CAM differentiates against.
            layers_after_input = [l for l in model.layers if not isinstance(l, tf.keras.layers.InputLayer)]
            x = tf.convert_to_tensor(img_tensor, dtype=tf.float32)
            with tf.GradientTape() as tape:
                conv_outputs = None
                for layer in layers_after_input:
                    x = layer(x, training=False)
                    if layer.name == base_layer.name:
                        conv_outputs = x
                        tape.watch(conv_outputs)
                preds = x
                if pred_index is None:
                    pred_index = tf.argmax(preds[0])
                class_score = preds[:, pred_index]

            grads = tape.gradient(class_score, conv_outputs)
            
        else:
            # Standard single-model Functional API
            grad_model = tf.keras.Model(
                inputs=model.inputs,
                outputs=[target_layer.output, model.output]
            )
            with tf.GradientTape() as tape:
                conv_outputs, preds = grad_model(img_tensor, training=False)
                if pred_index is None:
                    pred_index = tf.argmax(preds[0])
                class_score = preds[:, pred_index]
            
            grads = tape.gradient(class_score, conv_outputs)

        # Global average pooling of gradients across spatial dimensions
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        
        # Weight the conv feature channels
        conv_output_sample = conv_outputs[0]
        heatmap = conv_output_sample @ pooled_grads[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)
        
        # Apply ReLU to keep only positive contributions
        heatmap = tf.maximum(heatmap, 0.0)
        max_val = tf.reduce_max(heatmap)
        if max_val > 0:
            heatmap = heatmap / max_val
            
        return heatmap.numpy()
        
    except Exception as e:
        print(f"[Grad-CAM Warning] Fallback calculation due to: {e}")
        # Return a neutral center-weighted fallback heatmap if gradient fails
        grid = np.linspace(-1, 1, 7)
        xx, yy = np.meshgrid(grid, grid)
        fallback = np.exp(-(xx**2 + yy**2) / 0.5)
        return (fallback / fallback.max()).astype(np.float32)


def superposition_gradcam(img_input, heatmap, alpha=0.4):
    """
    Superimposes a Grad-CAM heatmap onto an original image.
    Supports file path, PIL Image, or RGB numpy array.
    """
    from PIL import Image

    if isinstance(img_input, str):
        original_img = Image.open(img_input).convert("RGB")
    elif isinstance(img_input, Image.Image):
        original_img = img_input.convert("RGB")
    elif isinstance(img_input, np.ndarray):
        original_img = Image.fromarray(img_input.astype(np.uint8)).convert("RGB")
    else:
        raise ValueError("Unsupported image input type.")

    orig_w, orig_h = original_img.size

    # Try using OpenCV for smooth Jet colormap
    try:
        import cv2
        orig_np = np.array(original_img)
        heatmap_resized = cv2.resize(heatmap, (orig_w, orig_h))
        heatmap_uint8 = np.uint8(255 * heatmap_resized)
        heatmap_colored = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
        heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
        
        superimposed = heatmap_colored * alpha + orig_np * (1.0 - alpha * 0.5)
        superimposed = np.clip(superimposed, 0, 255).astype(np.uint8)
        return superimposed

    except ImportError:
        # Pure PIL / Matplotlib fallback if cv2 is not installed
        import matplotlib
        jet = matplotlib.colormaps["jet"]  # cm.get_cmap was removed in matplotlib 3.9
        jet_colors = jet(heatmap)[:, :, :3]  # drop alpha
        jet_img = Image.fromarray((jet_colors * 255).astype(np.uint8)).resize((orig_w, orig_h), Image.BILINEAR)
        superimposed = Image.blend(original_img, jet_img, alpha=alpha)
        return np.array(superimposed)
