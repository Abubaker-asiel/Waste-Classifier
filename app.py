import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # Hides GPU/CUDA warnings

import gradio as gr
import numpy as np
from tensorflow import keras
from tensorflow.keras.preprocessing import image

# ──────────────────────────────────────────────
# 1. CONFIGURATION
# ──────────────────────────────────────────────
MODEL_PATH = r"C:\Users\abuba\Downloads\Waste Classifier\final_MobileNetV2_fixed.h5"
IMAGE_SIZE = (224, 224)

CLASS_NAMES = [
    'battery', 'biological', 'brown-glass', 'cardboard',
    'clothes', 'green-glass', 'metal', 'paper',
    'plastic', 'shoes', 'trash', 'white-glass'
]

# Small emoji map — purely cosmetic, makes the top-3 / result cards friendlier
CLASS_EMOJI = {
    'battery': '🔋', 'biological': '🍃', 'brown-glass': '🍾', 'cardboard': '📦',
    'clothes': '👕', 'green-glass': '🍶', 'metal': '🥫', 'paper': '📄',
    'plastic': '🧴', 'shoes': '👟', 'trash': '🗑️', 'white-glass': '🥛'
}

# ──────────────────────────────────────────────
# 2. LOAD SAVED MODEL (no retraining)
# ──────────────────────────────────────────────
model = keras.models.load_model(MODEL_PATH)
print("✅ Model loaded successfully!")
print(f"   Input shape : {model.input_shape}")

# ──────────────────────────────────────────────
# 3. PREDICTION FUNCTION
# ──────────────────────────────────────────────
def classify_waste(img):
    if img is None:
        empty_card = "<div class='result-placeholder'>Upload an image to see a prediction here.</div>"
        return empty_card, "", {}

    # Preprocessing: resize + batch dimension.
    # NOTE: no /255.0 rescaling here — this model expects raw [0,255]
    # pixel values; confirmed correct via testing against known images.
    img_resized = image.array_to_img(img).resize(IMAGE_SIZE)
    img_array = image.img_to_array(img_resized)
    img_array = np.expand_dims(img_array, axis=0)  # (1, H, W, 3)

    # Predict
    predictions = model.predict(img_array, verbose=0)[0]

    # Full class -> probability mapping (drives the built-in Label bar chart)
    all_probs = {CLASS_NAMES[i]: float(predictions[i]) for i in range(len(CLASS_NAMES))}

    # Top-1 prediction
    top_idx = int(np.argmax(predictions))
    predicted_class = CLASS_NAMES[top_idx]
    confidence = float(predictions[top_idx]) * 100
    emoji = CLASS_EMOJI.get(predicted_class, "♻️")

    # Top-3 predictions, rendered as a styled HTML card with mini progress bars
    top3_idx = np.argsort(predictions)[::-1][:3]
    rows_html = ""
    for rank, idx in enumerate(top3_idx, start=1):
        cls = CLASS_NAMES[idx]
        pct = float(predictions[idx]) * 100
        rows_html += f"""
        <div class="rank-row">
            <span class="rank-badge">#{rank}</span>
            <span class="rank-emoji">{CLASS_EMOJI.get(cls, '♻️')}</span>
            <span class="rank-name">{cls}</span>
            <span class="rank-pct">{pct:.1f}%</span>
            <div class="rank-bar-track">
                <div class="rank-bar-fill" style="width:{pct:.1f}%;"></div>
            </div>
        </div>
        """

    result_html = f"""
    <div class="result-card">
        <div class="result-top">
            <div class="result-emoji">{emoji}</div>
            <div>
                <div class="result-label">Predicted Class</div>
                <div class="result-class">{predicted_class}</div>
            </div>
            <div class="result-confidence">
                <div class="conf-value">{confidence:.1f}%</div>
                <div class="conf-label">confidence</div>
            </div>
        </div>
        <div class="result-divider"></div>
        <div class="result-subtitle">Top 3 Predictions</div>
        {rows_html}
    </div>
    """

    return result_html, all_probs


# ──────────────────────────────────────────────
# 4. THEME + CUSTOM CSS  (Axiom navy & bronze identity)
# ──────────────────────────────────────────────
theme = gr.themes.Soft(
    primary_hue=gr.themes.colors.blue,
    secondary_hue=gr.themes.colors.yellow,
    neutral_hue=gr.themes.colors.slate,
    font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"],
).set(
    body_background_fill="#0F1B33",
    body_background_fill_dark="#0F1B33",
    block_background_fill="#152442",
    block_background_fill_dark="#152442",
    block_border_color="#2A3C63",
    block_label_text_color="#C9D2E3",
    input_background_fill="#0F1B33",
    button_primary_background_fill="linear-gradient(90deg, #B08D57 0%, #C9A36A 100%)",
    button_primary_background_fill_hover="linear-gradient(90deg, #C9A36A 0%, #B08D57 100%)",
    button_primary_text_color="#0F1B33",
    body_text_color="#E7ECF6",
    block_title_text_color="#E7ECF6",
)

CUSTOM_CSS = """
#hero {
    text-align: center;
    padding: 28px 16px 8px 16px;
}
#hero h1 {
    font-size: 2.1rem;
    font-weight: 800;
    background: linear-gradient(90deg, #E7ECF6 0%, #B08D57 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 4px;
}
#hero p {
    color: #9AA7C2;
    font-size: 1.02rem;
    max-width: 640px;
    margin: 0 auto;
}
#hero .badges {
    margin-top: 14px;
    display: flex;
    justify-content: center;
    gap: 8px;
    flex-wrap: wrap;
}
.badge {
    background: #1D2E52;
    border: 1px solid #2A3C63;
    color: #C9A36A;
    padding: 4px 12px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.02em;
}
.result-placeholder {
    text-align: center;
    color: #6B7A9C;
    padding: 48px 12px;
    font-size: 0.95rem;
    border: 1.5px dashed #2A3C63;
    border-radius: 14px;
}
.result-card {
    background: linear-gradient(180deg, #17284B 0%, #12203E 100%);
    border: 1px solid #2A3C63;
    border-radius: 16px;
    padding: 20px 22px;
}
.result-top {
    display: flex;
    align-items: center;
    gap: 14px;
}
.result-emoji {
    font-size: 2.6rem;
    line-height: 1;
}
.result-label {
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #7C8AAD;
    margin-bottom: 2px;
}
.result-class {
    font-size: 1.5rem;
    font-weight: 800;
    color: #F1F4FA;
    text-transform: capitalize;
}
.result-confidence {
    margin-left: auto;
    text-align: right;
}
.conf-value {
    font-size: 1.5rem;
    font-weight: 800;
    color: #C9A36A;
}
.conf-label {
    font-size: 0.72rem;
    color: #7C8AAD;
    text-transform: uppercase;
    letter-spacing: 0.06em;
}
.result-divider {
    height: 1px;
    background: #2A3C63;
    margin: 16px 0 14px 0;
}
.result-subtitle {
    font-size: 0.75rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #7C8AAD;
    margin-bottom: 10px;
}
.rank-row {
    display: grid;
    grid-template-columns: 28px 22px 1fr auto;
    align-items: center;
    gap: 10px;
    margin-bottom: 10px;
    position: relative;
}
.rank-badge {
    font-size: 0.72rem;
    font-weight: 700;
    color: #7C8AAD;
}
.rank-emoji {
    font-size: 1.05rem;
}
.rank-name {
    font-weight: 600;
    color: #E7ECF6;
    text-transform: capitalize;
    font-size: 0.92rem;
}
.rank-pct {
    font-weight: 700;
    color: #C9A36A;
    font-size: 0.88rem;
}
.rank-bar-track {
    grid-column: 1 / -1;
    height: 5px;
    background: #0F1B33;
    border-radius: 999px;
    overflow: hidden;
    margin-top: -4px;
}
.rank-bar-fill {
    height: 100%;
    background: linear-gradient(90deg, #B08D57, #E3C08A);
    border-radius: 999px;
}
#footer-note {
    text-align: center;
    color: #5C6A8C;
    font-size: 0.8rem;
    padding: 18px 0 6px 0;
}
"""

# ──────────────────────────────────────────────
# 5. BUILD GRADIO INTERFACE
# ──────────────────────────────────────────────
with gr.Blocks(theme=theme, css=CUSTOM_CSS, title="Axiom · Waste Classifier") as demo:

    with gr.Column(elem_id="hero"):
        gr.HTML(
            """
            <h1>♻️ Waste Classifier</h1>
            <p>Upload a photo and an on-device MobileNetV2 model instantly sorts it into
            one of 12 waste categories — with confidence scores and full class breakdown.</p>
            <div class="badges">
                <span class="badge">MobileNetV2</span>
                <span class="badge">95.3% Accuracy</span>
                <span class="badge">12 Classes</span>
                <span class="badge">by Axiom</span>
            </div>
            """
        )

    with gr.Row(equal_height=True):
        with gr.Column(scale=1):
            image_input = gr.Image(
                type="numpy",
                label="Upload a Photo",
                sources=["upload", "webcam", "clipboard"],
                height=340,
            )
            submit_btn = gr.Button("🔍 Classify Waste", variant="primary", size="lg")

        with gr.Column(scale=1):
            result_html = gr.HTML(
                "<div class='result-placeholder'>Upload an image to see a prediction here.</div>"
            )
            all_probs_output = gr.Label(num_top_classes=12, label="All Class Probabilities")

    gr.Examples(
        examples=[],  # optionally add local sample image paths here, e.g. ["samples/bottle.jpg"]
        inputs=image_input,
        label="Try a sample image",
        visible=False,  # flip to True once you add example image paths above
    )

    gr.HTML(
        """
        <div id="footer-note">
            Built with MobileNetV2 · Deployed by Axiom — Develop Tomorrow, Today
        </div>
        """
    )

    submit_btn.click(
        fn=classify_waste,
        inputs=image_input,
        outputs=[result_html, all_probs_output],
    )
    image_input.change(
        fn=classify_waste,
        inputs=image_input,
        outputs=[result_html, all_probs_output],
    )

# ──────────────────────────────────────────────
# 6. LAUNCH
# ──────────────────────────────────────────────
if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=True
    )