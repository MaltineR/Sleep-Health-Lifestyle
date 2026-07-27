import streamlit as st
import pandas as pd
import pickle
import matplotlib.pyplot as plt


# Page configuration

st.set_page_config(
    page_title="Sleep Disorder Predictor",
    layout="wide"
)


# Load saved files

with open("models/all_models.pkl", "rb") as f:
    all_models = pickle.load(f)


with open("models/scaler.pkl", "rb") as f:
    scaler = pickle.load(f)


with open("models/features.pkl", "rb") as f:
    feature_columns = pickle.load(f)


df = pd.read_csv(
    "data/sleep_health_final.csv"
)



# Title

st.title("Sleep Disorder Predictor")

st.write(
    "Enter your information below to predict your sleep disorder risk."
)



# Model selection

st.sidebar.header("⚙️ Model Settings")


selected_model_name = st.sidebar.selectbox(
    "Choose Model",
    list(all_models.keys())
)


model, needs_scaling = all_models[selected_model_name]


st.sidebar.write(
    f"Selected Model: {selected_model_name}"
)



# User inputs

col1, col2 = st.columns(2)


with col1:

    gender = st.selectbox(
        "Gender",
        [
            "Male",
            "Female"
        ]
    )


    age = st.slider(
        "Age",
        20,
        80,
        35
    )


    occupation = st.selectbox(
        "Occupation",
        [
        "Accountant",
        "Doctor",
        "Engineer",
        "Lawyer",
        "Manager",
        "Nurse",
        "Sales Representative",
        "Salesperson",
        "Scientist",
        "Software Engineer",
        "Teacher"
        ]
    )


    sleep_duration = st.slider(
        "Sleep Duration (hours)",
        3.0,
        10.0,
        7.0
    )


    quality_of_sleep = st.slider(
        "Quality of Sleep",
        1,
        10,
        7
    )


    physical_activity = st.slider(
        "Physical Activity Level",
        0,
        100,
        50
    )


    stress_level = st.slider(
        "Stress Level",
        1,
        10,
        5
    )



with col2:

    bmi_category = st.selectbox(
        "BMI Category",
        [
            "Normal",
            "Overweight",
            "Obese"
        ]
    )


    heart_rate = st.slider(
        "Heart Rate",
        40,
        120,
        70
    )


    daily_steps = st.slider(
        "Daily Steps",
        0,
        20000,
        7000
    )


    bp_high = st.slider(
        "Blood Pressure High",
        80,
        200,
        120
    )


    bp_low = st.slider(
        "Blood Pressure Low",
        40,
        120,
        80
    )



# Prediction

if st.button(
    "🔮 Predict",
    use_container_width=True
):


    # Create empty dataframe with same features as training

    input_data = pd.DataFrame(
        0,
        index=[0],
        columns=feature_columns
    )


    # Numerical features

    input_data["Age"] = age
    input_data["Sleep Duration"] = sleep_duration
    input_data["Quality of Sleep"] = quality_of_sleep
    input_data["Physical Activity Level"] = physical_activity
    input_data["Stress Level"] = stress_level
    input_data["Heart Rate"] = heart_rate
    input_data["Daily Steps"] = daily_steps
    input_data["BP High"] = bp_high
    input_data["BP Low"] = bp_low



    # BMI ordinal encoding

    bmi_mapping = {
        "Normal": 0,
        "Overweight": 1,
        "Obese": 2
    }


    input_data["BMI Category"] = bmi_mapping[bmi_category]



    # Gender one-hot encoding

    gender_column = "Gender_" + gender


    if gender_column in input_data.columns:
        input_data[gender_column] = 1



    # Occupation one-hot encoding

    occupation_column = "Occupation_" + occupation


    if occupation_column in input_data.columns:
        input_data[occupation_column] = 1



    # Apply scaling if needed

    if needs_scaling:

        prediction_input = scaler.transform(
            input_data
        )

    else:

        prediction_input = input_data



    prediction = model.predict(
        prediction_input
    )[0]



    disorder_mapping = {
        0: "No Disorder",
        1: "Insomnia",
        2: "Sleep Apnea"
    }


    disorder_name = disorder_mapping[prediction]



    st.divider()


    result_col1, result_col2 = st.columns(2)



    with result_col1:

        st.subheader(
            "Prediction Result"
        )


        if disorder_name == "No Disorder":

            st.success(
                f"✅ Predicted: {disorder_name}"
            )

        else:

            st.warning(
                f"⚠️ Predicted: {disorder_name}"
            )



        if hasattr(model, "predict_proba"):

            probabilities = model.predict_proba(
                prediction_input
            )[0]


            st.write(
                "Prediction Confidence:"
            )


            classes = [
                "No Disorder",
                "Insomnia",
                "Sleep Apnea"
            ]


            for i, cls in enumerate(classes):

                st.write(
                    f"{cls}: {probabilities[i]*100:.1f}%"
                )

                st.progress(
                    float(probabilities[i])
                )



        st.write(
            "💡 Tips:"
        )


        if disorder_name == "Insomnia":

            st.info(
                "Try maintaining a regular sleep schedule and reducing screen time before bed."
            )


        elif disorder_name == "Sleep Apnea":

            st.info(
                "Consider consulting a healthcare professional if symptoms persist."
            )


        else:

            st.info(
                "Continue maintaining healthy sleep habits."
            )



    with result_col2:

        st.subheader(
            "You vs Dataset Average"
        )


        compare_data = pd.DataFrame({

            "Metric": [
                "Sleep Duration",
                "Quality of Sleep",
                "Stress Level",
                "Physical Activity"
            ],

            "You": [
                sleep_duration,
                quality_of_sleep,
                stress_level,
                physical_activity
            ],

            "Average": [
                df["Sleep Duration"].mean(),
                df["Quality of Sleep"].mean(),
                df["Stress Level"].mean(),
                df["Physical Activity Level"].mean()
            ]

        })


        fig, ax = plt.subplots(
            figsize=(8,5)
        )


        compare_data.set_index(
            "Metric"
        ).plot(
            kind="bar",
            ax=ax
        )


        plt.title(
            "Your Values vs Dataset Average"
        )


        plt.xticks(
            rotation=15
        )


        plt.tight_layout()


        st.pyplot(fig)



st.divider()

st.caption(
    "Built with Streamlit | Sleep Health and Lifestyle Dataset"
)