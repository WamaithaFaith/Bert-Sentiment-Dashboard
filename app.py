import streamlit as st
import pandas as pd

from sentiment_model import analyze_sentiment

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from transformers import pipeline


# ------------------------------
# Page Styling
# ------------------------------

st.markdown(
    """
    <style>

    /* Main page background */
    .stApp {
        background: linear-gradient(
            135deg,
            rgba(255,240,245,0.15),
            rgba(255,255,255,0.05)
        );
    }


    /* Floating transparent hearts */
    .heart {
        position: fixed;
        font-size: 80px;
        color: rgba(255, 105, 180, 0.18);
        z-index: 0;
        pointer-events: none;
    }


    .heart1 {
        top: 8%;
        left: 5%;
    }


    .heart2 {
        top: 25%;
        right: 8%;
    }


    .heart3 {
        bottom: 15%;
        left: 12%;
    }


    .heart4 {
        bottom: 25%;
        right: 18%;
    }


    .heart5 {
        top: 55%;
        left: 45%;
    }


    /* Put Streamlit content above hearts */
    .block-container {
        position: relative;
        z-index: 2;
    }


    /* Rounded metric boxes */
    div[data-testid="metric-container"] {

        background-color: rgba(255,255,255,0.08);
        border-radius: 15px;
        padding: 15px;

    }


    </style>


    <div class="heart heart1">♡</div>
    <div class="heart heart2">♡</div>
    <div class="heart heart3">♡</div>
    <div class="heart heart4">♡</div>
    <div class="heart heart5">♡</div>

    """,
    unsafe_allow_html=True
)

# ------------------------------
# Title
# ------------------------------

st.markdown(
    "<h1 style='color:#ff69b4;'>Faith's BERT Sentiment Analysis Dashboard</h1>",
    unsafe_allow_html=True
)

st.write(
    "Analyze emotional tone of text using a pre-trained BERT sentiment model."
)



# ------------------------------
# Model Evaluation
# ------------------------------

@st.cache_data
def evaluate_model():

    data = pd.read_csv("sentiment_data.csv")


    train_texts, test_texts, train_labels, test_labels = train_test_split(
        data["text"],
        data["label"],
        test_size=0.2,
        random_state=42
    )


    classifier = pipeline(
        "sentiment-analysis",
        model="distilbert-base-uncased-finetuned-sst-2-english"
    )


    predictions = []


    for text in test_texts:

        result = classifier(text)[0]

        if result["label"] == "POSITIVE":
            predictions.append(1)

        else:
            predictions.append(0)



    accuracy = accuracy_score(
        test_labels,
        predictions
    )


    precision = precision_score(
        test_labels,
        predictions
    )


    recall = recall_score(
        test_labels,
        predictions
    )


    f1 = f1_score(
        test_labels,
        predictions
    )


    cm = confusion_matrix(
        test_labels,
        predictions
    )


    return accuracy, precision, recall, f1, cm



accuracy, precision, recall, f1, cm = evaluate_model()



# ------------------------------
# User Sentiment Prediction
# ------------------------------

text = st.text_area(
    "Enter your text below:",
    height=150
)


if st.button("Click to Analyze Sentiment"):


    if text.strip():


        result = analyze_sentiment(text)


        st.subheader("Analysis Result")


        st.write(
            "Sentiment:",
            result["sentiment"]
        )


        st.write(
            "Confidence:",
            f'{result["confidence"]}%'
        )


        if result["sentiment"] == "POSITIVE":

            st.success("The text is positive 😊")

        else:

            st.error("The text is negative 😞")



    else:

        st.warning(
            "Please enter some text."
        )



# ------------------------------
# Evaluation Results
# ------------------------------

st.divider()


st.subheader("Model Evaluation Metrics")


col1, col2 = st.columns(2)


with col1:

    st.metric(
        "Accuracy",
        f"{accuracy:.2f}"
    )

    st.metric(
        "Precision",
        f"{precision:.2f}"
    )


with col2:

    st.metric(
        "Recall",
        f"{recall:.2f}"
    )

    st.metric(
        "F1 Score",
        f"{f1:.2f}"
    )



# ------------------------------
# Confusion Matrix
# ------------------------------

st.subheader("Confusion Matrix")


cm_df = pd.DataFrame(
    cm,
    index=[
        "Actual Negative",
        "Actual Positive"
    ],
    columns=[
        "Predicted Negative",
        "Predicted Positive"
    ]
)


st.dataframe(cm_df)



# ------------------------------
# Chart
# ------------------------------

st.subheader("Test Dataset Sentiment Distribution")


chart_data = pd.DataFrame(
    {
        "Sentiment": [
            "Negative",
            "Positive"
        ],

        "Count": [
            cm[0][0] + cm[0][1],
            cm[1][0] + cm[1][1]
        ]
    }
)


st.bar_chart(
    chart_data.set_index("Sentiment")
)



# ------------------------------
# Error Analysis
# ------------------------------

st.divider()


st.subheader("Error Analysis")


st.write(
    """
The BERT model performs well on clear positive and negative sentences.
However, sentiment classification can become difficult when dealing with
sarcasm, mixed emotions, ambiguous language, or domain-specific words.

A larger and more diverse dataset would provide a stronger evaluation of
real-world model performance.
"""
)