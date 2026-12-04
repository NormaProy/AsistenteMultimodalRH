import streamlit as st
import requests

# URL de la API Flask en Render
API_URL = "https://asistentemultimodalrh.onrender.com"

st.set_page_config(
    page_title="Asistente RH",
    page_icon="🤖",
    layout="wide"
)

st.title(
    "🤖 Asistente Inteligente Multimodal RH"
)

st.markdown("---")

# ==================================================
# CHATBOT
# ==================================================

st.header("💬 Chatbot NLP")

consulta = st.text_area(
    "Escribe tu consulta"
)

if st.button(
    "Analizar Consulta"
):

    response = requests.post(

        API_URL + "/predict-text",

        json={
            "texto": consulta
        }

    )

    st.json(
        response.json()
    )

st.markdown("---")

# ==================================================
# CLASIFICADOR
# ==================================================

st.header("📄 Clasificador Visual")

archivo = st.file_uploader(

    "Seleccione PDF o Imagen",

    type=[
        "pdf",
        "jpg",
        "jpeg",
        "png"
    ]

)

categoria = None

if archivo is not None:

    files = {
        "file": archivo
    }

    response = requests.post(

        API_URL + "/predict-document",

        files=files

    )

    resultado_documento = response.json()

    st.json(
        resultado_documento
    )

    categoria = resultado_documento.get(
        "categoria"
    )

st.markdown("---")

# ==================================================
# AGENTE RH
# ==================================================

st.header("🧠 Agente Inteligente RH")

if st.button(
    "Resolver Caso"
):

    payload = {

        "consulta": consulta,
        "categoria": categoria

    }

    response = requests.post(

        API_URL + "/smart-assistant",

        data=payload

    )

    resultado = response.json()

    st.success(
        resultado["respuesta"]
    )

    st.json(resultado)

st.markdown("---")

st.caption(
    "Asistente Inteligente Multimodal de Recursos Humanos"
)
