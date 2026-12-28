import re
from collections import defaultdict
import cv2
import numpy as np
import streamlit as st
import tensorflow as tf

# ==========================================================
# EDITABLE SETTINGS
# ==========================================================
AUTHOR_NAME = "Pranav, Yashika & Vedant"  # Change this to your name
DATASET_URL = "https://www.kaggle.com/datasets/mayurmahurkar/stanford-car-body-type-data"
MODEL_PATH = "vehicle_model.keras"

CLASSES = [
    "AM General Hummer SUV 2000", "Acura Integra Type R 2001", "Acura RL Sedan 2012",
    "Acura TL Sedan 2012", "Acura TL Type-S 2008", "Acura TSX Sedan 2012",
    "Acura ZDX Hatchback 2012", "Aston Martin V8 Vantage Convertible 2012",
    "Aston Martin V8 Vantage Coupe 2012", "Aston Martin Virage Convertible 2012",
    "Aston Martin Virage Coupe 2012", "Audi 100 Sedan 1994", "Audi 100 Wagon 1994",
    "Audi A5 Coupe 2012", "Audi R8 Coupe 2012", "Audi RS 4 Convertible 2008",
    "Audi S4 Sedan 2007", "Audi S4 Sedan 2012", "Audi S5 Convertible 2012",
    "Audi S5 Coupe 2012", "Audi S6 Sedan 2011", "Audi TT Hatchback 2011",
    "Audi TT RS Coupe 2012", "Audi TTS Coupe 2012", "Audi V8 Sedan 1994",
    "BMW 1 Series Convertible 2012", "BMW 1 Series Coupe 2012", "BMW 3 Series Sedan 2012",
    "BMW 3 Series Wagon 2012", "BMW 6 Series Convertible 2007", "BMW ActiveHybrid 5 Sedan 2012",
    "BMW M3 Coupe 2012", "BMW M5 Sedan 2010", "BMW M6 Convertible 2010", "BMW X3 SUV 2012",
    "BMW X5 SUV 2007", "BMW X6 SUV 2012", "BMW Z4 Convertible 2012", "Bentley Arnage Sedan 2009",
    "Bentley Continental Flying Spur Sedan 2007", "Bentley Continental GT Coupe 2007",
    "Bentley Continental GT Coupe 2012", "Bentley Continental Supersports Conv. Convertible 2012",
    "Bentley Mulsanne Sedan 2011", "Bugatti Veyron 16.4 Convertible 2009",
    "Bugatti Veyron 16.4 Coupe 2009", "Buick Enclave SUV 2012", "Buick Rainier SUV 2007",
    "Buick Regal GS 2012", "Buick Verano Sedan 2012", "Cadillac CTS-V Sedan 2012",
    "Cadillac Escalade EXT Crew Cab 2007", "Cadillac SRX SUV 2012",
    "Chevrolet Avalanche Crew Cab 2012", "Chevrolet Camaro Convertible 2012",
    "Chevrolet Cobalt SS 2010", "Chevrolet Corvette Convertible 2012",
    "Chevrolet Corvette Ron Fellows Edition Z06 2007", "Chevrolet Corvette ZR1 2012",
    "Chevrolet Express Cargo Van 2007", "Chevrolet Express Van 2007", "Chevrolet HHR SS 2010",
    "Chevrolet Impala Sedan 2007", "Chevrolet Malibu Hybrid Sedan 2010",
    "Chevrolet Malibu Sedan 2007", "Chevrolet Monte Carlo Coupe 2007",
    "Chevrolet Silverado 1500 Classic Extended Cab 2007",
    "Chevrolet Silverado 1500 Extended Cab 2012",
    "Chevrolet Silverado 1500 Hybrid Crew Cab 2012",
    "Chevrolet Silverado 1500 Regular Cab 2012",
    "Chevrolet Silverado 2500HD Regular Cab 2012", "Chevrolet Sonic Sedan 2012",
    "Chevrolet Tahoe Hybrid SUV 2012", "Chevrolet TrailBlazer SS 2009",
    "Chevrolet Traverse SUV 2012", "Chrysler 300 SRT-8 2010", "Chrysler Aspen SUV 2009",
    "Chrysler Crossfire Convertible 2008", "Chrysler PT Cruiser Convertible 2008",
    "Chrysler Sebring Convertible 2010", "Chrysler Town and Country Minivan 2012",
    "Daewoo Nubira Wagon 2002", "Dodge Caliber Wagon 2007", "Dodge Caliber Wagon 2012",
    "Dodge Caravan Minivan 1997", "Dodge Challenger SRT8 2011", "Dodge Charger SRT-8 2009",
    "Dodge Charger Sedan 2012", "Dodge Dakota Club Cab 2007", "Dodge Dakota Crew Cab 2010",
    "Dodge Durango SUV 2007", "Dodge Durango SUV 2012", "Dodge Journey SUV 2012",
    "Dodge Magnum Wagon 2008", "Dodge Ram Pickup 3500 Crew Cab 2010",
    "Dodge Ram Pickup 3500 Quad Cab 2009", "Dodge Sprinter Cargo Van 2009",
    "Eagle Talon Hatchback 1998", "FIAT 500 Abarth 2012", "FIAT 500 Convertible 2012",
    "Ferrari 458 Italia Convertible 2012", "Ferrari 458 Italia Coupe 2012",
    "Ferrari California Convertible 2012", "Ferrari FF Coupe 2012", "Fisker Karma Sedan 2012",
    "Ford E-Series Wagon Van 2012", "Ford Edge SUV 2012", "Ford Expedition EL SUV 2009",
    "Ford F-150 Regular Cab 2007", "Ford F-150 Regular Cab 2012",
    "Ford F-450 Super Duty Crew Cab 2012", "Ford Fiesta Sedan 2012", "Ford Focus Sedan 2007",
    "Ford Freestar Minivan 2007", "Ford GT Coupe 2006", "Ford Mustang Convertible 2007",
    "Ford Ranger SuperCab 2011", "GMC Acadia SUV 2012", "GMC Canyon Extended Cab 2012",
    "GMC Savana Van 2012", "GMC Terrain SUV 2012", "GMC Yukon Hybrid SUV 2012",
    "Geo Metro Convertible 1993", "HUMMER H2 SUT Crew Cab 2009", "HUMMER H3T Crew Cab 2010",
    "Honda Accord Coupe 2012", "Honda Accord Sedan 2012", "Honda Odyssey Minivan 2007",
    "Honda Odyssey Minivan 2012", "Hyundai Accent Sedan 2012", "Hyundai Azera Sedan 2012",
    "Hyundai Elantra Sedan 2007", "Hyundai Elantra Touring Hatchback 2012",
    "Hyundai Genesis Sedan 2012", "Hyundai Santa Fe SUV 2012",
    "Hyundai Sonata Hybrid Sedan 2012", "Hyundai Sonata Sedan 2012",
    "Hyundai Tucson SUV 2012", "Hyundai Veloster Hatchback 2012",
    "Hyundai Veracruz SUV 2012", "Infiniti G Coupe IPL 2012", "Infiniti QX56 SUV 2011",
    "Isuzu Ascender SUV 2008", "Jaguar XK XKR 2012", "Jeep Compass SUV 2012",
    "Jeep Grand Cherokee SUV 2012", "Jeep Liberty SUV 2012", "Jeep Patriot SUV 2012",
    "Jeep Wrangler SUV 2012", "Lamborghini Aventador Coupe 2012",
    "Lamborghini Diablo Coupe 2001", "Lamborghini Gallardo LP 570-4 Superleggera 2012",
    "Lamborghini Reventon Coupe 2008", "Land Rover LR2 SUV 2012",
    "Land Rover Range Rover SUV 2012", "Lincoln Town Car Sedan 2011",
    "MINI Cooper Roadster Convertible 2012", "Maybach Landaulet Convertible 2012",
    "Mazda Tribute SUV 2011", "McLaren MP4-12C Coupe 2012",
    "Mercedes-Benz 300-Class Convertible 1993", "Mercedes-Benz C-Class Sedan 2012",
    "Mercedes-Benz E-Class Sedan 2012", "Mercedes-Benz S-Class Sedan 2012",
    "Mercedes-Benz SL-Class Coupe 2009", "Mercedes-Benz Sprinter Van 2012",
    "Mitsubishi Lancer Sedan 2012", "Nissan 240SX Coupe 1998", "Nissan Juke Hatchback 2012",
    "Nissan Leaf Hatchback 2012", "Nissan NV Passenger Van 2012", "Plymouth Neon Coupe 1999",
    "Porsche Panamera Sedan 2012", "Ram C-V Cargo Van Minivan 2012",
    "Rolls-Royce Ghost Sedan 2012", "Rolls-Royce Phantom Drophead Coupe Convertible 2012",
    "Rolls-Royce Phantom Sedan 2012", "Scion xD Hatchback 2012", "Spyker C8 Convertible 2009",
    "Spyker C8 Coupe 2009", "Suzuki Aerio Sedan 2007", "Suzuki Kizashi Sedan 2012",
    "Suzuki SX4 Hatchback 2012", "Suzuki SX4 Sedan 2012", "Tesla Model S Sedan 2012",
    "Toyota 4Runner SUV 2012", "Toyota Camry Sedan 2012", "Toyota Corolla Sedan 2012",
    "Toyota Sequoia SUV 2012", "Volkswagen Beetle Hatchback 2012",
    "Volkswagen Golf Hatchback 1991", "Volkswagen Golf Hatchback 2012",
    "Volvo 240 Sedan 1993", "Volvo C30 Hatchback 2012", "Volvo XC90 SUV 2007",
    "smart fortwo Convertible 2012",
]

# Handle multi-word brands cleanly when parsing CLASSES
MULTI_WORD_BRANDS = ("AM General", "Aston Martin", "Land Rover")


def build_brand_summary(class_list):
    """Groups class names into {Brand: {'years': set(), 'models': list()}}."""
    summary = defaultdict(lambda: {"years": set(), "models": []})
    for name in class_list:
        brand = next((b for b in MULTI_WORD_BRANDS if name.startswith(b + " ")), name.split()[0])
        year_match = re.search(r"\b(19|20)\d{2}\b", name)
        if year_match:
            summary[brand]["years"].add(int(year_match.group(0)))
        summary[brand]["models"].append(name)

    rows = []
    for brand in sorted(summary.keys(), key=lambda x: x.lower()):
        years = sorted(summary[brand]["years"])
        year_range = f"{years[0]}" if years[0] == years[-1] else f"{years[0]}–{years[-1]}"
        rows.append({
            "Brand": brand,
            "Year Range": year_range,
            "Models": len(summary[brand]["models"]),
            "List": summary[brand]["models"],
        })
    return rows


BRAND_ROWS = build_brand_summary(CLASSES)

st.set_page_config(
    page_title="Car Model Predictor",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ==========================================================
# MINIMALIST WEBSITE STYLING (CSS)
# ==========================================================
st.markdown(
    """
    <style>
    .block-container {
        max-width: 1080px;
        padding-top: 2.5rem;
        padding-bottom: 3rem;
    }
    .hero {
        text-align: center;
        padding: 2.5rem 1rem 2rem 1rem;
        border-bottom: 1px solid rgba(128, 128, 128, 0.25);
        margin-bottom: 2.2rem;
    }
    .hero h1 {
        font-family: "Century Gothic", "Inter", sans-serif;
        font-size: 3rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        margin-bottom: 0.4rem;
    }
    .hero .author {
        font-size: 1rem;
        opacity: 0.7;
        margin-bottom: 1rem;
    }
    .hero .subtitle {
        font-size: 1.05rem;
        max-width: 640px;
        margin: 0 auto 1.2rem auto;
        opacity: 0.85;
        line-height: 1.5;
    }
    .dataset-pill {
        display: inline-block;
        padding: 0.45rem 1.1rem;
        border-radius: 999px;
        border: 1px solid rgba(128, 128, 128, 0.4);
        text-decoration: none;
        font-size: 0.9rem;
        font-weight: 500;
        color: inherit !important;
        transition: background-color 0.2s ease;
    }
    .dataset-pill:hover {
        background-color: rgba(128, 128, 128, 0.12);
    }
    .info-card {
        border: 1px solid rgba(128, 128, 128, 0.25);
        border-radius: 12px;
        padding: 1.35rem 1.5rem;
        height: 100%;
    }
    .info-card h3 {
        margin-top: 0;
        font-size: 1.1rem;
        font-weight: 600;
        margin-bottom: 0.6rem;
    }
    .info-card p, .info-card li {
        font-size: 0.94rem;
        opacity: 0.85;
        line-height: 1.55;
    }
    .footer {
        text-align: center;
        margin-top: 3.5rem;
        padding-top: 1.5rem;
        border-top: 1px solid rgba(128, 128, 128, 0.2);
        font-size: 0.85rem;
        opacity: 0.6;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)


model = load_model()

# ==========================================================
# HERO HEADER
# ==========================================================
st.markdown(
    f"""
    <div class="hero">
        <h1>Car Model Predictor</h1>
        <div class="author">Made by {AUTHOR_NAME}</div>
        <div class="subtitle">
            Upload a photograph of any car to identify its make, model, and year across
            {len(CLASSES)} classes spanning {len(BRAND_ROWS)} brands (1991–2012).
        </div>
        <a class="dataset-pill" href="{DATASET_URL}" target="_blank">
            View Dataset on Kaggle ↗
        </a>
    </div>
    """,
    unsafe_allow_html=True,
)

# ==========================================================
# PREDICTION SECTION
# ==========================================================
st.subheader("Try the Predictor")
uploaded = st.file_uploader(
    "Upload a car image (JPG, JPEG, or PNG)",
    type=["jpg", "jpeg", "png"],
    label_visibility="collapsed",
)

if uploaded:
    file_bytes = np.frombuffer(uploaded.read(), np.uint8)
    bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    if bgr is None:
        st.error("Could not decode the image. Please upload a valid JPG or PNG file.")
    else:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        orig_h, orig_w = rgb.shape[:2]

        resized = cv2.resize(rgb, (224, 224)).astype(np.float32)
        probs = model.predict(np.expand_dims(resized, axis=0), verbose=0)[0]

        sorted_idx = np.argsort(probs)[::-1]
        best_idx = int(sorted_idx[0])
        best_class = CLASSES[best_idx]
        best_conf = float(probs[best_idx]) * 100

        col_img, col_res = st.columns([1.15, 1], gap="large")

        with col_img:
            st.image(rgb, caption=f"{uploaded.name} · {orig_w} × {orig_h} px", use_container_width=True)

        with col_res:
            st.markdown("#### Prediction")
            st.markdown(
                f"""
                <div style="margin-bottom: 0.75rem;">
                    <div style="font-size: 0.85rem; opacity: 0.7; margin-bottom: 0.15rem;">Car Model</div>
                    <div style="font-size: 1.7rem; font-weight: 700; line-height: 1.25; word-wrap: break-word;">
                        {best_class}
                    </div>
                    <div style="font-size: 0.95rem; opacity: 0.8; margin-top: 0.35rem;">
                        Confidence: <strong>{best_conf:.1f}%</strong>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.progress(float(probs[best_idx]))

            if best_conf < 40:
                st.warning("Low confidence prediction — try a clearer side or 3/4 view of a single car.")

            st.markdown("#### Top 5 Matches")
            for rank, idx in enumerate(sorted_idx[:5], start=1):
                st.write(f"**{rank}. {CLASSES[int(idx)]}** — {probs[int(idx)] * 100:.2f}%")

        st.markdown("#### Top 10 Confidence Distribution")
        chart_data = {CLASSES[int(idx)]: float(probs[int(idx)]) * 100 for idx in sorted_idx[:10]}
        st.bar_chart(chart_data, horizontal=True)

else:
    st.info("Upload a photo of a car above to get an instant prediction and confidence breakdown.")

# ==========================================================
# MODEL & TRAINING PROCESS SECTION
# ==========================================================
st.markdown("<br>", unsafe_allow_html=True)
col_model, col_train = st.columns(2, gap="large")

with col_model:
    st.markdown(
        f"""
        <div class="info-card">
            <h3>Model Used</h3>
            <p>
                Built with <strong>TensorFlow / Keras</strong> using transfer learning on a
                pre-trained <strong>MobileNetV2</strong> convolutional backbone (ImageNet weights).
            </p>
            <ul>
                <li><strong>Input Shape:</strong> 224 × 224 × 3 (RGB)</li>
                <li><strong>Preprocessing:</strong> Built-in pixel rescaling to <code>[-1, 1]</code></li>
                <li><strong>Classification Head:</strong> GlobalAveragePooling2D → Dropout(0.2) → Dense({len(CLASSES)}, Softmax)</li>
                <li><strong>Image Decoding:</strong> OpenCV (<code>cv2.imdecode</code>) — no Pillow dependency</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col_train:
    st.markdown(
        """
        <div class="info-card">
            <h3>Training Process</h3>
            <ul>
                <li><strong>Transfer Learning:</strong> MobileNetV2 base frozen (<code>trainable = False</code>) so only the new classification head updates</li>
                <li><strong>Optimizer:</strong> Adam</li>
                <li><strong>Loss Function:</strong> Sparse Categorical Crossentropy</li>
                <li><strong>Export Format:</strong> Saved as a single lightweight <code>.keras</code> model file for deployment</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )
# ==========================================================
# SUPPORTED BRANDS & YEAR RANGES SECTION
# ==========================================================
st.markdown("<br>", unsafe_allow_html=True)
with st.expander(f"Supported Brands & Year Ranges ({len(BRAND_ROWS)} brands · {len(CLASSES)} models · 1991–2012)"):
    search = st.text_input("Filter by brand or model name (e.g., BMW, Mustang, SUV)", "")
    query = search.strip().lower()

    # Build a clean header + clickable rows where clicking the model count toggles the list
    st.markdown(
        """
        <style>
        .brand-row {
            border-bottom: 1px solid rgba(128, 128, 128, 0.2);
            padding: 0.45rem 0;
        }
        .brand-row summary {
            display: grid;
            grid-template-columns: 2fr 1.2fr 1fr;
            align-items: center;
            cursor: pointer;
            list-style: none;
            font-size: 0.94rem;
            padding: 0.2rem 0.4rem;
            border-radius: 6px;
        }
        .brand-row summary::-webkit-details-marker {
            display: none;
        }
        .brand-row summary:hover {
            background-color: rgba(128, 128, 128, 0.1);
        }
        .brand-header {
            display: grid;
            grid-template-columns: 2fr 1.2fr 1fr;
            font-weight: 600;
            font-size: 0.85rem;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            opacity: 0.65;
            padding: 0.4rem;
            border-bottom: 1px solid rgba(128, 128, 128, 0.35);
            margin-top: 0.5rem;
        }
        .model-count-pill {
            display: inline-block;
            padding: 0.15rem 0.6rem;
            border-radius: 999px;
            border: 1px solid rgba(128, 128, 128, 0.35);
            font-size: 0.82rem;
            text-align: center;
            width: fit-content;
        }
        .model-dropdown {
            padding: 0.5rem 0.8rem 0.4rem 1.2rem;
            margin: 0.25rem 0 0 0;
            font-size: 0.88rem;
            opacity: 0.88;
            line-height: 1.65;
        }
        </style>
        <div class="brand-header">
            <div>Brand</div>
            <div>Year Range</div>
            <div>Models (click to view)</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    matched_rows = [
        r for r in BRAND_ROWS
        if not query
        or query in r["Brand"].lower()
        or any(query in m.lower() for m in r["List"])
    ]

    if not matched_rows:
        st.caption("No matching brands or models found.")
    else:
        rows_html = []
        for r in matched_rows:
            models_li = "".join(f"<li>{m}</li>" for m in sorted(r["List"]))
            rows_html.append(
                f"""
                <details class="brand-row">
                    <summary>
                        <div><strong>{r['Brand']}</strong></div>
                        <div>{r['Year Range']}</div>
                        <div><span class="model-count-pill">{r['Models']} ▾</span></div>
                    </summary>
                    <ul class="model-dropdown">
                        {models_li}
                    </ul>
                </details>
                """
            )
        st.markdown("".join(rows_html), unsafe_allow_html=True)

# ==========================================================
# FOOTER
# ==========================================================
st.markdown(
    f"""
    <div class="footer">
        Car Model Predictor · Built by {AUTHOR_NAME} with TensorFlow, OpenCV &amp; Streamlit
    </div>
    """,
    unsafe_allow_html=True,
)
