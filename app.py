import streamlit as st
import tensorflow as tf
import numpy as np
import keras


# model = tf.keras.models.load_model('heart_model.h5')
model = keras.models.load_model('heart.h5')

feature_order = ['id','age','sex','cp','trestbps','chol','fbs','restecg','thalch','exang','oldpeak','slope','ca','thal']


def main():

    st.set_page_config(
        page_title='Heart Disease Prediction App',
        page_icon='❤️ '
    )

    st.title('❤️ Heart Disease Prediction App')
    st.header(
        'Enter Patient Details Below'
    )

    with st.sidebar:
        st.markdown(
            """
        Column Descriptions:

    id (Unique id for each patient)
    age (Age of the patient in years)
    origin (place of study)
    sex (Male/Female)
    cp chest pain type ([typical angina, atypical angina, non-anginal, asymptomatic])
    trestbps resting blood pressure (resting blood pressure (in mm Hg on admission to the hospital))
    chol (serum cholesterol in mg/dl)
    fbs (if fasting blood sugar > 120 mg/dl)
    restecg (resting electrocardiographic results) -- Values: [normal, stt abnormality, lv hypertrophy]
    thalach: maximum heart rate achieved
    exang: exercise-induced angina (True/ False)
    oldpeak: ST depression induced by exercise relative to rest
    slope: the slope of the peak exercise ST segment
    ca: number of major vessels (0-3) colored by fluoroscopy
    thal: [normal; fixed defect; reversible defect]
    num: the predicted attribute

            """
        )

    # -----Input Fields-----
    id_val = st.number_input("Patient ID",min_value=1,max_value=9999,value=1)
    age = st.number_input('Age',min_value=1,max_value=120,value=56)
    sex = st.selectbox('Sex (1 = Male,0 = Female)', [0,1])
    cp = st.selectbox('Chest Pain Type (0 - 3)', [0,1,2,3])
    trestbps = st.number_input('Resting Blood Pressure',value=145)
    chol = st.number_input('Cholestrol Level',value=233)
    fbs = st.selectbox('Fasting Blood Sugar > 120 mg/dl (1 = Yes, 0 = No)',[0,1])
    restecg = st.selectbox('Rest ECG Results (0-2)',[0,1,2])
    thalch = st.number_input('Max Heart Rate Achieved',value=178)
    exang = st.selectbox('Exercise Induced Angina (1 = Yes, 0 = No)',[0,1])
    oldpeak = st.number_input('ST Depression',value=3.6)
    slope = st.selectbox('Slope (0 - 2)', [0,1,2])
    ca = st.selectbox('Number of Major Vesels (0 - 3)',[0,1,2,3])
    thal = st.selectbox('Thal (0 - 3)', [0,1,2,3])

    # ---Predict Button----
    if st.button('Predict'):
        sample ={
            'id':id_val,
            'age':age,
            'sex':sex,
            'cp':cp,
            'trestbps':trestbps,
            'chol':chol,
            'fbs':fbs,
            'restecg':restecg,
            'thalch':thalch,
            'exang':exang,
            'oldpeak':oldpeak,
            'slope':slope,
            'ca':ca,
            'thal':thal
        }

        input_row = np.array([[sample[f] for f in feature_order]],dtype=np.float32)

        pred = model.predict(input_row)[0][0]

        # st.subheader(f"Prediction Probability: {pred*100:.2f}%")

        # if pred > 0.5:
        #     st.error("🚨 High Risk of Heart Disease!")
        # else:
        #     st.success("✅ Low Risk of Heart Disease")


        from langchain_google_genai import ChatGoogleGenerativeAI
        from langchain_groq import ChatGroq
        from langchain.prompts import PromptTemplate
        from langchain_core.messages import HumanMessage
        from dotenv import load_dotenv
        import os

        load_dotenv()
        # apikey = os.getenv('GEMINI_API_KEY')
        apikey = os.getenv('GROQ_API_KEY')

        # llm = ChatGoogleGenerativeAI(model="gemini-12.5-pro",temperature=0.5,api_key=apikey)
        llm = llm = ChatGroq(  
                            model="llama-3.1-8b-instant",  
                            temperature=0.0,  
                            max_retries=2
        )

        template = """
            You are a medical information assistant.
            A machine learning model estimated a {probability:.2f}% likelihood of possible heart disease.
            Provide:
            - A calm, easy-to-understand explanation of what this probability means
            - General lifestyle advice (NOT mmdeical diagnosis)
            - When someone should consider talking to a doctor
            - 2-3 factors that may influence heart health

            STRICTLY DO NOT GIVE MEDICAL DIAGNOSIS.)nly provide educational guidance.

            """

        prompt = PromptTemplate(
            input_variables=['probability'],
            template = template
            )
        
        response = llm(
            [HumanMessage(content=prompt.format(probability=pred*100))]
        )
        st.write(response.content)

# https://www.medparkhospital.com/ja-JP/disease-and-treatment/heart-disease
if __name__=='__main__':
    main()