import streamlit as st
import torch
import segmentation_models_pytorch as smp
import numpy as np
from PIL import Image

# ---------------------------------------------------------
# 1. PAGE CONFIGURATION & DESIGN INJECTION
# ---------------------------------------------------------
st.set_page_config(page_title="AI Flood Detection", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&display=swap');
    html, body, [class*="css"]  { font-family: 'Inter', sans-serif; background-color: #F8F9FA; }
    
    .header-banner {
        background: linear-gradient(135deg, #1A73E8 0%, #0D47A1 100%);
        padding: 24px;
        border-radius: 12px;
        color: #FFFFFF;
        margin-bottom: 24px;
        box-shadow: 0 4px 8px 3px rgba(60, 64, 67, 0.12), 0 1px 3px rgba(60, 64, 67, 0.08);
    }
    .header-banner h1 { margin: 0; font-weight: 600; font-size: 32px; letter-spacing: -0.01em; color: white; }
    .header-banner p { margin: 6px 0 0 0; font-size: 16px; opacity: 0.95; }
    </style>
""", unsafe_allow_html=True)

st.markdown("""
    <div class="header-banner">
        <h1>AI-Based Flood Detection</h1>
        <p>Real-time autonomous drone telemetry and hydrological mask generation.</p>
    </div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# 2. AI MODEL INITIALIZATION (CACHED)
# ---------------------------------------------------------
@st.cache_resource
def load_model(weights_path="flood_model_weights.pth"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Reverted to resnet34 to match the current weights file
    model = smp.Unet(encoder_name="resnet34", encoder_weights=None, in_channels=3, classes=1)
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.to(device)
    model.eval()
    return model, device

model, device = load_model()

# ---------------------------------------------------------
# 3. TABBED UI NAVIGATION
# ---------------------------------------------------------
tab_inference, tab_about, tab_instructions = st.tabs(["🔴 Live Scan", "📖 Project Overview", "⚙️ How to Use"])

# --- TAB 2: PROJECT OVERVIEW (About & Purpose) ---
with tab_about:
    st.markdown("### Mission Statement")
    st.write("This deep learning prototype autonomously maps floodwater inundation zones using aerial UAV (drone) telemetry. By replacing manual visual surveying with real-time AI inference, this tool provides immediate situational awareness for civil engineers, emergency responders, and urban hydrologists.")
    
    st.markdown("### Technical Architecture")
    st.write("The system relies on a convolutional neural network (CNN) optimized for pixel-level semantic segmentation.")
    st.markdown("""
    * **Model Backbone (ResNet34):** Acts as the encoder to extract deep spatial features from the raw drone imagery using pre-trained weights.
    * **Network Architecture (UNet):** Decodes the extracted features, using skip-connections to reconstruct the spatial boundaries of the water with high precision.
    * **Loss Optimization:** Trained using a hybrid **Binary Cross-Entropy (BCE) + Dice Loss** function to mathematically penalize the model for missing difficult water edges.
    * **Data Pipeline:** Model trained on a curated dataset of 290 UAV image/mask pairs. Inputs are strictly normalized and processed as 512x512 PyTorch tensors.
    """)

    st.markdown("### Project Contributors")
    st.write("*Developed and presented for Seminar evaluation.*")
    st.markdown("""
    * Bharvad Nidhi
    * Sakhija Rishi
    * Laxmidhar Husen
    * Joshi Mauli
    """)

# --- TAB 3: INSTRUCTIONS ---
with tab_instructions:
    st.markdown("### Standard Operating Procedure")
    
    st.markdown("#### 1. Data Acquisition")
    st.write("Obtain a top-down aerial photograph from a drone or UAV. For best results, ensure the image is taken during daylight hours with clear visibility of the ground terrain. Supported file formats: `.jpg`, `.jpeg`, `.png`.")
    
    st.markdown("#### 2. System Input")
    st.write("Navigate to the **Live Scan** tab. Use the sidebar upload tool to ingest the raw telemetry file into the system.")
    
    st.markdown("#### 3. Automated Inference")
    st.write("Once uploaded, the backend pipeline takes over:")
    st.markdown("""
    * **Preprocessing:** The image is mathematically resized to 512x512 pixels and converted into a normalized 3-channel matrix.
    * **Forward Pass:** The matrix is passed through the exported `flood_model_weights.pth` model brain.
    * **Thresholding:** The AI outputs a probability map. Any pixel with >50% probability of being water is converted to a strict binary output (`1`).
    """)

    st.markdown("#### 4. Output Interpretation")
    st.write("The system will output a side-by-side comparison. The right panel displays the **Generated Binary Mask**. Pure white areas represent the model's high-confidence prediction of floodwater, while black areas represent dry land or physical structures. A calculation of the total flooded area versus land area will be provided below the images.")

# --- TAB 1: LIVE INFERENCE (The Main UI) ---
with tab_inference:
    with st.sidebar:
        st.markdown("### Telemetry Input")
        uploaded_file = st.file_uploader("Upload raw UAV image", type=['jpg', 'jpeg', 'png'])
        st.markdown("---")
        st.markdown("**Status:** <span style='color:#137333'>Ready for Inference</span>", unsafe_allow_html=True)

    if uploaded_file is not None:
        raw_image = Image.open(uploaded_file).convert("RGB")
        
        with st.spinner('Generating binary flood mask and calculating coverage area...'):
            # Preprocessing
            input_image = raw_image.resize((512, 512))
            img_array = np.array(input_image, dtype=np.float32) / 255.0
            img_array = np.transpose(img_array, (2, 0, 1))
            input_tensor = torch.tensor(img_array).unsqueeze(0).to(device)

            # Inference
            with torch.no_grad():
                output = model(input_tensor)
                probability = torch.sigmoid(output)
                prediction_mask = (probability > 0.5).float().cpu().squeeze().numpy()
                
            # Convert binary mask (0.0 or 1.0) to visual image format (0 or 255)
            visual_mask = (prediction_mask * 255).astype(np.uint8)

            # Display side-by-side (Keeping the focus purely on the mask image)
            st.markdown("### Hydrological Scan Results")
            st.markdown("<br>", unsafe_allow_html=True)
            img_col1, img_col2 = st.columns(2)
            
            with img_col1:
                st.markdown("**Original UAV Feed**")
                st.image(raw_image, use_column_width=True)
                
            with img_col2:
                st.markdown("**AI Generated Binary Mask**")
                st.image(visual_mask, use_column_width=True, clamp=True)

            # ---------------------------------------------------------
            # NEW: FLOOD VS. LAND AREA CALCULATION & DISPLAY
            # ---------------------------------------------------------
            st.markdown("---")
            st.markdown("### 📊 Flood vs. Land Area Analysis")
            
            # Calculate metrics
            total_pixels = prediction_mask.size
            water_pixels = np.sum(prediction_mask == 1.0)
            land_pixels = total_pixels - water_pixels
            
            flood_percentage = (water_pixels / total_pixels) * 100
            land_percentage = (land_pixels / total_pixels) * 100
            
            # Display metrics in 3 columns
            metric_col1, metric_col2, metric_col3 = st.columns(3)
            with metric_col1:
                st.metric(label="Total Flood Pixels", value=f"{water_pixels:,}")
            with metric_col2:
                st.metric(label="💧 Water Coverage", value=f"{flood_percentage:.2f}%")
            with metric_col3:
                st.metric(label="🪨 Land Coverage", value=f"{land_percentage:.2f}%")
                
            # Severity Warning
            if flood_percentage > 50:
                st.error("🚨 Critical Flooding Detected: Over 50% of the surveyed area is inundated.")
            elif flood_percentage > 20:
                st.warning("⚠️ Moderate Flooding Detected: Significant water accumulation present.")
            elif flood_percentage > 0:
                st.success("✅ Minimal Flooding Detected: Small water patches present.")
            else:
                st.info("✅ No Flooding Detected: The area appears clear.")
                
    else:
        st.info("Awaiting telemetry data. Please upload a drone image in the sidebar to initialize the scan.")