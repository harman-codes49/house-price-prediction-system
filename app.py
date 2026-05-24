import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

# -----------------------------------
# PAGE CONFIG
# -----------------------------------
st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏡",
    layout="wide"
)

# -----------------------------------
# CUSTOM CSS
# -----------------------------------
st.markdown("""
<style>

.stApp {
    background-color: #fff0f5;
}

/* MAIN TITLE */
.main-title {
    font-size: 60px;
    font-weight: bold;
    color: #d63384;
}

.subtitle {
    font-size: 22px;
    color: #6c757d;
}

/* CARD DESIGN */
.card {
    background-color: white;
    padding: 25px;
    border-radius: 20px;
    box-shadow: 0px 4px 15px rgba(0,0,0,0.08);
    margin-bottom: 20px;
}

/* BUTTON */
.stButton>button {
    background: linear-gradient(to right, #ff4da6, #ff66b2);
    color: white;
    border-radius: 12px;
    height: 55px;
    width: 100%;
    font-size: 20px;
    border: none;
    font-weight: bold;
}

.stButton>button:hover {
    background: linear-gradient(to right, #e60073, #ff3385);
    color: white;
}

/* INPUT BOXES */
div[data-baseweb="input"] {
    border-radius: 10px;
}

</style>
""", unsafe_allow_html=True)

# -----------------------------------
# LOAD DATA
# -----------------------------------
train = pd.read_csv("train.csv")

features = [
    "OverallQual",
    "GrLivArea",
    "GarageCars",
    "TotalBsmtSF",
    "FullBath",
    "YearBuilt"
]

X = train[features]
y = train["SalePrice"]

# -----------------------------------
# SPLIT DATA
# -----------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# -----------------------------------
# MODEL
# -----------------------------------
model = RandomForestRegressor(random_state=42)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)

# -----------------------------------
# HERO SECTION
# -----------------------------------
col1, col2 = st.columns([1.2,1])

with col1:
    st.markdown("""
    <div style='padding-top:40px'>
        <p class='main-title'>
        House Price<br>Prediction App
        </p>

        <p class='subtitle'>
        Predict the price of your dream house using Machine Learning ✨
        </p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.image(
        "https://images.unsplash.com/photo-1568605114967-8130f3a36994?q=80&w=1200&auto=format&fit=crop",
        use_container_width=True
    )

st.write("")

# -----------------------------------
# MAIN LAYOUT
# -----------------------------------
left, right = st.columns([1,1])

# -----------------------------------
# LEFT SIDE
# -----------------------------------
with left:

    st.markdown("<div class='card'>", unsafe_allow_html=True)

    st.subheader("📊 Training Data Preview")

    st.dataframe(train.head())

    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("<div class='card'>", unsafe_allow_html=True)

    st.subheader("📈 Model Performance")

    st.success("✅ Model Trained Successfully!")

    st.metric("Mean Absolute Error", f"{mae:.2f}")

    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("<div class='card'>", unsafe_allow_html=True)

    st.subheader("ℹ️ About This App")

    st.write("""
    This app uses Machine Learning (Random Forest Regressor)
    to predict house prices based on:
    
    - Overall Quality
    - Living Area
    - Garage Capacity
    - Basement Area
    - Bathrooms
    - Year Built
    """)

    st.image(
        "https://cdn-icons-png.flaticon.com/512/69/69524.png",
        width=150
    )

    st.markdown("</div>", unsafe_allow_html=True)

# -----------------------------------
# RIGHT SIDE
# -----------------------------------
with right:

    st.markdown("<div class='card'>", unsafe_allow_html=True)

    st.subheader("🏠 Enter House Details")

    overall_qual = st.slider(
        "Overall Quality",
        1,
        10,
        5
    )

    gr_liv_area = st.number_input(
        "Ground Living Area (sq ft)",
        500,
        5000,
        1500
    )

    garage_cars = st.slider(
        "Garage Capacity",
        0,
        5,
        2
    )

    total_bsmt_sf = st.number_input(
        "Basement Area (sq ft)",
        0,
        3000,
        800
    )

    full_bath = st.slider(
        "Full Bathrooms",
        0,
        5,
        2
    )

    year_built = st.number_input(
        "Year Built",
        1900,
        2025,
        2000
    )

    if st.button("💖 Predict House Price"):

        input_data = pd.DataFrame({
            "OverallQual": [overall_qual],
            "GrLivArea": [gr_liv_area],
            "GarageCars": [garage_cars],
            "TotalBsmtSF": [total_bsmt_sf],
            "FullBath": [full_bath],
            "YearBuilt": [year_built]
        })

        prediction = model.predict(input_data)

        st.balloons()

        st.success(
            f"🏡 Predicted House Price: ${prediction[0]:,.2f}"
        )

    st.markdown("</div>", unsafe_allow_html=True)

# -----------------------------------
# FOOTER
# -----------------------------------
st.write("")
st.markdown(
    "<h5 style='text-align:center; color:#d63384'>Made with ❤️ using Streamlit</h5>",
    unsafe_allow_html=True
)