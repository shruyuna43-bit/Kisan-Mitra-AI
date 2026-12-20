
import streamlit as st
from PIL import Image
import numpy as np
import tensorflow as tf
import json
from pathlib import Path

try:
    import tensorflow as tf
    MODEL_AVAILABLE = True
    MODEL_ERROR = None
except Exception as e:
    tf = None
    MODEL_AVAILABLE = False
    MODEL_ERROR = str(e)


# ---------------- LOAD TRAINED AI MODEL ----------------

@st.cache_resource
def load_model():
    model_path = Path("kisan_mitra_model.keras")

    if not MODEL_AVAILABLE:
        return None

    if not model_path.exists():
        return None

    try:
        return tf.keras.models.load_model(str(model_path))
    except Exception as e:
        st.error(f"Model loading error: {e}")
        return None

model = load_model()

def preprocess_image(image):
    image = image.convert("RGB")
    image = image.resize((224, 224))

    image_array = np.array(image)
    image_array = image_array / 255.0

    image_array = np.expand_dims(image_array, axis=0)

    return image_array

CLASS_NAMES = [
    "Early Blight",
    "Late Blight",
    "Healthy"
]  
# ---------------- PAGE SETTINGS ----------------

st.set_page_config(
    page_title="Kisan Mitra | Smart Farming Assistant",
    page_icon="🌱",
    layout="wide"
)

# ---------------- TRANSLATIONS ----------------

translations = {
    "English": {
        "home": "Home",
        "doctor": "AI Crop Doctor",
        "guide": "Farming Guide",
        "about": "About Us",
        "welcome": "Welcome to Kisan Mitra!",
        "subtitle": "A smarter and greener future for every farmer.",
        "intro": "Your friendly farming companion. Understand your crops, explore farming tips and discover the power of Artificial Intelligence.",
        "start": "🌿 Explore Kisan Mitra",
        "features": "How can we help you today?",
        "crop_title": "📸 AI Crop Doctor",
        "crop_desc": "Upload a photo of a crop leaf to check for possible diseases.",
        "guide_title": "🌾 Farming Guide",
        "guide_desc": "Learn simple tips about crops, soil and plant care.",
        "weather_title": "☀️ Smart Farming",
        "weather_desc": "Explore useful information for better farming.",
        "easy": "Made for every generation",
        "easy_desc": "Easy enough for children to use with their parents and grandparents.",
        "footer": "Growing a healthier tomorrow, together.",
        "choose": "Choose your language",
        "doctor_text": "Upload a crop leaf photo here. AI analysis will be added next.",
        "guide_text": "Simple crop-care information will be available here.",
        "about_text": "Kisan Mitra is an AI-powered farming assistant created by Team HackHers."
    },
    "हिंदी": {
        "home": "होम",
        "doctor": "फसल डॉक्टर",
        "guide": "खेती की जानकारी",
        "about": "हमारे बारे में",
        "welcome": "किसान मित्र में आपका स्वागत है!",
        "subtitle": "हर किसान के लिए एक स्मार्ट और हरित भविष्य।",
        "intro": "आपका खेती में मददगार साथी। अपनी फसलों को समझें, खेती के सुझाव जानें और कृत्रिम बुद्धिमत्ता की शक्ति का लाभ उठाएँ।",
        "start": "🌿 किसान मित्र देखें",
        "features": "आज हम आपकी कैसे मदद कर सकते हैं?",
        "crop_title": "📸 एआई फसल डॉक्टर",
        "crop_desc": "संभावित बीमारी की जाँच के लिए पत्ते की फोटो अपलोड करें।",
        "guide_title": "🌾 खेती की जानकारी",
        "guide_desc": "फसल, मिट्टी और पौधों की देखभाल के आसान सुझाव जानें।",
        "weather_title": "☀️ स्मार्ट खेती",
        "weather_desc": "बेहतर खेती के लिए उपयोगी जानकारी देखें।",
        "easy": "हर पीढ़ी के लिए आसान",
        "easy_desc": "बच्चे भी अपने माता-पिता और दादा-दादी के साथ इसे आसानी से इस्तेमाल कर सकते हैं।",
        "footer": "मिलकर एक स्वस्थ कल उगाएँ।",
        "choose": "अपनी भाषा चुनें",
        "doctor_text": "यहाँ फसल के पत्ते की फोटो अपलोड करें। एआई जाँच जल्द जोड़ी जाएगी।",
        "guide_text": "यहाँ फसल की देखभाल की आसान जानकारी मिलेगी।",
        "about_text": "किसान मित्र टीम HackHers द्वारा बनाया गया एआई आधारित खेती सहायक है।"
    },
    "ਪੰਜਾਬੀ": {
        "home": "ਮੁੱਖ ਪੰਨਾ",
        "doctor": "ਏਆਈ ਫ਼ਸਲ ਡਾਕਟਰ",
        "guide": "ਖੇਤੀਬਾੜੀ ਗਾਈਡ",
        "about": "ਸਾਡੇ ਬਾਰੇ",
        "welcome": "ਕਿਸਾਨ ਮਿੱਤਰ ਵਿੱਚ ਤੁਹਾਡਾ ਸੁਆਗਤ ਹੈ!",
        "subtitle": "ਹਰ ਕਿਸਾਨ ਲਈ ਇੱਕ ਸਮਾਰਟ ਅਤੇ ਹਰਿਆ-ਭਰਿਆ ਭਵਿੱਖ।",
        "intro": "ਖੇਤੀਬਾੜੀ ਵਿੱਚ ਤੁਹਾਡਾ ਮਦਦਗਾਰ ਸਾਥੀ। ਆਪਣੀਆਂ ਫ਼ਸਲਾਂ ਨੂੰ ਸਮਝੋ, ਖੇਤੀ ਦੇ ਸੁਝਾਅ ਸਿੱਖੋ ਅਤੇ ਆਰਟੀਫ਼ਿਸ਼ਲ ਇੰਟੈਲੀਜੈਂਸ ਦੀ ਮਦਦ ਲਵੋ।",
        "start": "🌿 ਕਿਸਾਨ ਮਿੱਤਰ ਵੇਖੋ",
        "features": "ਅੱਜ ਅਸੀਂ ਤੁਹਾਡੀ ਕਿਵੇਂ ਮਦਦ ਕਰ ਸਕਦੇ ਹਾਂ?",
        "crop_title": "📸 ਏਆਈ ਫ਼ਸਲ ਡਾਕਟਰ",
        "crop_desc": "ਸੰਭਾਵਿਤ ਬਿਮਾਰੀ ਦੀ ਜਾਂਚ ਲਈ ਪੱਤੇ ਦੀ ਤਸਵੀਰ ਅਪਲੋਡ ਕਰੋ।",
        "guide_title": "🌾 ਖੇਤੀਬਾੜੀ ਗਾਈਡ",
        "guide_desc": "ਫ਼ਸਲਾਂ, ਮਿੱਟੀ ਅਤੇ ਪੌਦਿਆਂ ਦੀ ਸੰਭਾਲ ਬਾਰੇ ਸੌਖੇ ਸੁਝਾਅ ਸਿੱਖੋ।",
        "weather_title": "☀️ ਸਮਾਰਟ ਖੇਤੀ",
        "weather_desc": "ਬਿਹਤਰ ਖੇਤੀ ਲਈ ਲਾਭਦਾਇਕ ਜਾਣਕਾਰੀ ਵੇਖੋ।",
        "easy": "ਹਰ ਪੀੜ੍ਹੀ ਲਈ ਆਸਾਨ",
        "easy_desc": "ਬੱਚੇ ਵੀ ਆਪਣੇ ਮਾਪਿਆਂ ਅਤੇ ਦਾਦਾ-ਦਾਦੀ ਨਾਲ ਇਸਨੂੰ ਆਸਾਨੀ ਨਾਲ ਵਰਤ ਸਕਦੇ ਹਨ।",
        "footer": "ਆਓ ਮਿਲ ਕੇ ਇੱਕ ਸਿਹਤਮੰਦ ਭਵਿੱਖ ਉਗਾਈਏ।",
        "choose": "ਆਪਣੀ ਭਾਸ਼ਾ ਚੁਣੋ",
        "doctor_text": "ਇੱਥੇ ਫ਼ਸਲ ਦੇ ਪੱਤੇ ਦੀ ਤਸਵੀਰ ਅਪਲੋਡ ਕਰੋ। ਏਆਈ ਜਾਂਚ ਅਗਲੇ ਪੜਾਅ ਵਿੱਚ ਜੋੜੀ ਜਾਵੇਗੀ।",
        "guide_text": "ਇੱਥੇ ਫ਼ਸਲਾਂ ਦੀ ਸੰਭਾਲ ਬਾਰੇ ਸੌਖੀ ਜਾਣਕਾਰੀ ਮਿਲੇਗੀ।",
        "about_text": "ਕਿਸਾਨ ਮਿੱਤਰ ਟੀਮ HackHers ਵੱਲੋਂ ਬਣਾਇਆ ਗਿਆ ਏਆਈ ਖੇਤੀਬਾੜੀ ਸਹਾਇਕ ਹੈ।"
    }
}

# ---------------- CUSTOM DESIGN ----------------

st.markdown("""
<style>
.stApp {
    background-color: #f4f8ee;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

h1, h2, h3 {
    color: #245b35;
}

.hero {
    background: linear-gradient(120deg, #d9f0d5, #fff4d6);
    padding: 38px 30px;
    border-radius: 22px;
    border: 1px solid #dcebd5;
    text-align: center;
}

.hero h1 {
    font-size: 42px;
    color: #205c32;
}

.hero p {
    font-size: 18px;
    color: #355d40;
}

.feature-card {
    background: white;
    padding: 22px;
    border-radius: 18px;
    border: 1px solid #e0eadb;
    min-height: 185px;
    box-shadow: 0 3px 12px rgba(30, 70, 35, 0.06);
}

.stButton button {
    background-color: #287a42;
    color: white;
    border-radius: 12px;
    border: none;
    min-height: 48px;
    font-weight: bold;
}

.stButton button:hover {
    background-color: #1d5e32;
    color: white;
}

footer {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)

# ---------------- LANGUAGE SELECTOR ----------------

st.sidebar.title("🌱 Kisan Mitra")

language = st.sidebar.selectbox(
    "🌍 Choose your language / भाषा चुनें / ਭਾਸ਼ਾ ਚੁਣੋ",
    ["English", "हिंदी", "ਪੰਜਾਬੀ"]
)

t = translations[language]

# ---------------- NAVIGATION ----------------

page = st.sidebar.radio(
    t["choose"],
    [t["home"], t["doctor"], t["guide"], t["about"]]
)

# ---------------- HOME PAGE ----------------

if page == t["home"]:

    st.markdown(f"""
    <div class="hero">
        <h1>🌱 {t["welcome"]}</h1>
        <p><b>{t["subtitle"]}</b></p>
        <p>{t["intro"]}</p>
    </div>
    """, unsafe_allow_html=True)

    st.write("")

    st.header(t["features"])

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown(f"""
        <div class="feature-card">
            <h2>📸</h2>
            <h3>{t["crop_title"]}</h3>
            <p>{t["crop_desc"]}</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div class="feature-card">
            <h2>🌾</h2>
            <h3>{t["guide_title"]}</h3>
            <p>{t["guide_desc"]}</p>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown(f"""
        <div class="feature-card">
            <h2>☀️</h2>
            <h3>{t["weather_title"]}</h3>
            <p>{t["weather_desc"]}</p>
        </div>
        """, unsafe_allow_html=True)

    st.write("")
    st.success("👨‍👩‍👧 " + t["easy"])
    st.write(t["easy_desc"])

    st.divider()

    st.markdown(
        "<h3 style='text-align:center;color:#287a42;'>"
        + t["footer"] +
        "</h3>",
        unsafe_allow_html=True
    )

# ---------------- AI CROP DOCTOR ----------------

elif page == t["doctor"]:

    st.title(t["crop_title"])
    st.write(t["doctor_text"])

    # Translated labels
    labels = {
        "English": {
            "crop": "Select your crop",
            "tomato": "Tomato",
            "upload": "Upload a leaf photograph",
            "analyse": "🔍 Analyse Leaf",
            "preview": "Your uploaded photograph",
            "success": "Photograph uploaded successfully!",
            "model_error": "AI Model not found. Please check your model file.",
            "analysis_success": "Leaf analysis completed!",
            "result": "Analysis Result",
            "disease": "Detected Disease",
            "confidence": "Model Confidence",
            "symptoms": "Symptoms",
            "guidance": "Recommended Guidance",
            "uncertain": "Prediction is uncertain. Please upload a clearer photograph.",
            "error": "Analysis error"
        },

        "हिंदी": {
            "crop": "अपनी फसल चुनें",
            "tomato": "टमाटर",
            "upload": "पत्ते की तस्वीर अपलोड करें",
            "analyse": "🔍 पत्ते की जाँच करें",
            "preview": "आपकी अपलोड की गई तस्वीर",
            "success": "तस्वीर सफलतापूर्वक अपलोड हो गई!",
            "model_error": "AI मॉडल नहीं मिला। कृपया मॉडल फ़ाइल जाँचें।",
            "analysis_success": "पत्ते की जाँच पूरी हुई!",
            "result": "जाँच का परिणाम",
            "disease": "पहचानी गई बीमारी",
            "confidence": "मॉडल का विश्वास स्तर",
            "symptoms": "लक्षण",
            "guidance": "सुझाव",
            "uncertain": "परिणाम निश्चित नहीं है। कृपया साफ तस्वीर अपलोड करें।",
            "error": "जाँच में त्रुटि"
        },

        "ਪੰਜਾਬੀ": {
            "crop": "ਆਪਣੀ ਫ਼ਸਲ ਚੁਣੋ",
            "tomato": "ਟਮਾਟਰ",
            "upload": "ਪੱਤੇ ਦੀ ਤਸਵੀਰ ਅਪਲੋਡ ਕਰੋ",
            "analyse": "🔍 ਪੱਤੇ ਦੀ ਜਾਂਚ ਕਰੋ",
            "preview": "ਤੁਹਾਡੀ ਅਪਲੋਡ ਕੀਤੀ ਤਸਵੀਰ",
            "success": "ਤਸਵੀਰ ਸਫਲਤਾਪੂਰਵਕ ਅਪਲੋਡ ਹੋ ਗਈ!",
            "model_error": "AI ਮਾਡਲ ਨਹੀਂ ਮਿਲਿਆ। ਮਾਡਲ ਫਾਈਲ ਦੀ ਜਾਂਚ ਕਰੋ।",
            "analysis_success": "ਪੱਤੇ ਦੀ ਜਾਂਚ ਪੂਰੀ ਹੋ ਗਈ!",
            "result": "ਜਾਂਚ ਦਾ ਨਤੀਜਾ",
            "disease": "ਪਛਾਣੀ ਗਈ ਬਿਮਾਰੀ",
            "confidence": "ਮਾਡਲ ਦਾ ਭਰੋਸਾ ਪੱਧਰ",
            "symptoms": "ਲੱਛਣ",
            "guidance": "ਸੁਝਾਅ",
            "uncertain": "ਨਤੀਜਾ ਪੱਕਾ ਨਹੀਂ ਹੈ। ਕਿਰਪਾ ਕਰਕੇ ਸਾਫ਼ ਤਸਵੀਰ ਅਪਲੋਡ ਕਰੋ।",
            "error": "ਜਾਂਚ ਵਿੱਚ ਗਲਤੀ"
        }
    }

    text = labels[language]

    # Disease information
    DISEASE_INFO = {

        "Early Blight": {
            "symptoms": "Brown spots with concentric ring patterns, mainly on older leaves.",
            "guidance": "Remove severely affected leaves where appropriate, avoid wetting foliage, and seek local agricultural guidance."
        },

        "Late Blight": {
            "symptoms": "Dark, irregular lesions that may spread rapidly across leaves.",
            "guidance": "Inspect nearby plants, avoid handling wet foliage, and consult an agricultural expert promptly."
        },

        "Healthy": {
            "symptoms": "No obvious disease symptoms detected by the AI model.",
            "guidance": "Continue regular watering, crop monitoring and proper plant care."
        }
    }

    st.subheader(text["crop"])

    crop = st.selectbox(
        text["crop"],
        [text["tomato"]]
    )

    uploaded_file = st.file_uploader(
        text["upload"],
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        image = Image.open(uploaded_file).convert("RGB")

        st.image(
            image,
            caption=text["preview"],
            use_container_width=True
        )

        st.success(text["success"])

        # ---------------- AI ANALYSIS ----------------

        if st.button(text["analyse"]):

            if model is None:

                st.error(text["model_error"])

            else:

                try:

                    # Preprocess image
                    processed_image = preprocess_image(image)

                    # Model prediction
                    predictions = model.predict(
                        processed_image,
                        verbose=0
                    )

                    predicted_index = int(
                        np.argmax(predictions[0])
                    )

                    predicted_class = CLASS_NAMES[predicted_index]

                    confidence = float(
                        np.max(predictions[0])
                    ) * 100

                    st.success(text["analysis_success"])

                    st.divider()

                    st.subheader("🌿 " + text["result"])

                    st.write(
                        f"**{text['disease']}:** {predicted_class}"
                    )

                    st.metric(
                        text["confidence"],
                        f"{confidence:.2f}%"
                    )

                    # ---------------- STEP 5: SYMPTOMS ----------------

                    if confidence < 60:

                        st.warning(text["uncertain"])

                    elif predicted_class in DISEASE_INFO:

                        info = DISEASE_INFO[predicted_class]

                        st.subheader("🔍 " + text["symptoms"])

                        st.write(info["symptoms"])

                        st.subheader("🌱 " + text["guidance"])

                        st.write(info["guidance"])

                    else:

                        st.warning(
                            "Unknown prediction. Please consult an agricultural expert."
                        )

                    st.caption(
                        "Note: AI predictions are preliminary and should be verified by an agricultural expert."
                    )

                except Exception as e:

                    st.error(f"{text['error']}: {e}")

# ---------------- FARMING GUIDE ----------------

elif page == t["guide"]:

    st.title("🌾 Farming Knowledge Centre")

    st.markdown("""
    <div class="hero">
        <h1>🌱 Grow Smarter, Farm Better!</h1>
        <p>Simple and useful farming knowledge for healthier crops
        and a greener future.</p>
    </div>
    """, unsafe_allow_html=True)

    st.write("")

    st.subheader("🌿 Explore Essential Farming Tips")

    col1, col2 = st.columns(2)

    with col1:
        with st.container(border=True):
            st.subheader("🌱 1. Soil Health")
            st.write("""
            - Check soil condition before planting.
            - Add suitable organic matter to improve soil structure.
            - Avoid excessive fertilizer use.
            - Consider soil testing to understand nutrient requirements.
            """)

        with st.container(border=True):
            st.subheader("💧 2. Smart Irrigation")
            st.write("""
            - Water crops according to their growth stage.
            - Check soil moisture before irrigation.
            - Avoid unnecessary overwatering.
            - Prefer efficient irrigation methods where suitable.
            """)

        with st.container(border=True):
            st.subheader("🌾 3. Crop Management")
            st.write("""
            - Select seeds suitable for your local climate.
            - Follow recommended sowing practices.
            - Remove weeds regularly.
            - Monitor crop growth throughout the season.
            """)

    with col2:
        with st.container(border=True):
            st.subheader("🐛 4. Pest and Disease Care")
            st.write("""
            - Inspect leaves and stems regularly.
            - Look for unusual spots, colour changes and damage.
            - Identify the problem before choosing a treatment.
            - Seek agricultural expert advice when needed.
            """)

        with st.container(border=True):
            st.subheader("🌻 5. Sustainable Farming")
            st.write("""
            - Use natural resources responsibly.
            - Consider crop rotation.
            - Reduce unnecessary chemical applications.
            - Protect soil and water resources.
            """)

        with st.container(border=True):
            st.subheader("🌦️ 6. Weather Awareness")
            st.write("""
            - Check local weather forecasts.
            - Plan irrigation around expected rainfall.
            - Monitor weather warnings.
            - Take suitable precautions during extreme weather.
            """)

    st.divider()

    st.subheader("💡 Quick Farming Reminders")

    tips = [
        "Healthy soil is the foundation of healthy crops.",
        "Regular crop inspection helps identify problems early.",
        "Use fertilizers according to soil-test results and crop needs.",
        "Choose crop varieties suitable for your region.",
        "Ask agricultural experts when disease identification is uncertain."
    ]

    for tip in tips:
        st.success("🌿 " + tip)

    st.info(
        "Note: These are general educational farming tips. "
        "Crop-specific decisions should consider local soil, "
        "weather and agricultural expert recommendations."
    )
# ---------------- ABOUT US ----------------

elif page == t["about"]:

    st.title("🌱 About Kisan Mitra")

    st.markdown("""
    <div class="hero">
        <h1>🌾 KISAN MITRA</h1>
        <h3>Your AI-Powered Farming Assistant</h3>
        <p>
        Making farming knowledge more accessible through
        technology, artificial intelligence and innovation.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.write("")

    st.subheader("🌿 Our Story")

    st.write("""
    Kisan Mitra is an AI-powered farming assistant created by
    **Team Zyphora**.

    Our aim is to make useful farming information easier to
    access and help users understand possible crop-health
    problems with the support of Artificial Intelligence.

    We believe technology can play an important role in making
    agriculture more informed, accessible and sustainable.
    """)

    st.divider()

    st.subheader("🎯 Our Mission")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="feature-card">
            <h2>🌱</h2>
            <h3>Crop Awareness</h3>
            <p>
            Help users explore possible crop-leaf diseases
            through AI-based image analysis.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="feature-card">
            <h2>📚</h2>
            <h3>Farming Knowledge</h3>
            <p>
            Provide accessible information about crop care,
            soil health and sustainable farming.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="feature-card">
            <h2>🤖</h2>
            <h3>Technology for Agriculture</h3>
            <p>
            Explore how Artificial Intelligence can support
            better-informed farming decisions.
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.divider()

    st.subheader("👩‍💻 Meet the Contributor")

    st.markdown("""
    <div style="
        background: linear-gradient(120deg,#d9f0d5,#fff4d6);
        padding: 30px;
        border-radius: 20px;
        border: 1px solid #dcebd5;
        text-align: center;
    ">
        <h1>👩‍🌾</h1>
        <h2 style="color:#205c32;">Shruti</h2>
        <h4>Creator and Sole Contributor</h4>
        <p>
        Working on the development and improvement of
        Kisan Mitra, bringing together AI technology
        and useful agricultural information.
        </p>
        <h3>🌱 Team Zyphora</h3>
    </div>
    """, unsafe_allow_html=True)

    st.write("")
    st.divider()

    st.subheader("🚀 Our Vision")

    st.write("""
    We envision a future where technology and agricultural
    knowledge work together to make farming information
    easier to understand and access.

    Kisan Mitra is a step towards that vision.
    """)

    st.success(
        "🌾 Kisan Mitra — Growing a smarter and greener future!"
    )

    st.caption(
        "AI-generated crop predictions are preliminary and "
        "should be verified by an agricultural expert."
    )