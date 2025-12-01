import streamlit as st
import tensorflow as tf
import numpy as np
import keras


# model = tf.keras.models.load_model('heart_model.h5')
model = keras.models.load_model('heart.h5')

feature_order = ['id','age','sex','cp','trestbps','chol','fbs','restecg','thalch','exang','oldpeak','slope','ca','thal']



##############RAG APPLICATION###########
#1. Data Ingestion
from pypdf import PdfReader
from io import BytesIO

def get_pdf_text(pdf_docs):
    text = ""
    for pdf in pdf_docs:
        # Case 1: Streamlit's UploadedFile
        if hasattr(pdf, 'read'):
            pdf_bytes = pdf.read()
        # Case 2: Raw bytes already
        elif isinstance(pdf, bytes):
            pdf_bytes = pdf
        else:
            raise ValueError('Unsupported PDF input type')
        
        # Wrap into BytesIO so pypdf can seek()
        pdf_file = BytesIO(pdf_bytes)

        try:
            pdf_reader = PdfReader(pdf_file)
            for page in pdf_reader.pages:
                text += page.extract_text() or ""
        except Exception as e:
            print(f" Failed to read PDF; {e}")
        return text

#2. Text Splitting
from langchain.text_splitter import RecursiveCharacterTextSplitter

def get_chunks(text):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size = 1000,
        chunk_overlap = 100
    )
    chunks = text_splitter.split_text(text)
    return chunks

#3. Embeddings and Vectorstore
from langchain_community.embeddings import JinaEmbeddings
from langchain.vectorstores import FAISS

def get_vectorestore(chunks):
    embeddings = JinaEmbeddings(model_name='jina-embeddings-v2-base-en')
    vectorestore = FAISS.from_texts(chunks,embedding=embeddings)
    vectorestore.save_local('Faiss.index')

#4. Prompting,Model,Chain
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chains.question_answering import load_qa_chain

def get_conversation():
    template = """
            You are a medical information assistant.
            A deep learning model estimated a {probability:.2f}% likelihood of possible heart disease.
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
    model = ChatGoogleGenerativeAI(model="gemini-2.5-pro",
                                   temperature=0.4)
    chain = load_qa_chain(model,chain_type='stuff',prompt=prompt)

    return chain
    
#5. User Input, Chain,Retrieval
def user_input(user_question):
    embeddings = JinaEmbeddings(model_name="jina-embeddings-v2-base-en")
    db = FAISS.load_local("Faiss.index",embeddings,allow_dangerous_deserialization=True)
    docs = db.similarity_search(user_question)

    chain = get_conversation()
    response = chain.invoke(
        {
        'input_documents':docs,
         'question':user_question
         },
    )
    print(response)
    st.write('Reply :',response['output_text'])

#6. Steamlit Application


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
        llm = ChatGroq(  
                            model="llama-3.1-8b-instant",  
                            temperature=0.7,  
                            max_retries=2,
                            api_key=apikey
        )

        template = """
            You are a medical information assistant.
            A deep learning model estimated a {probability:.2f}% likelihood of possible heart disease.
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