from flask import Flask, request, jsonify
import nltk
import spacy
import unicodedata
import cv2
import pytesseract

try:
    print("TESSERACT VERSION:")
    print(pytesseract.get_tesseract_version())
except Exception as e:
    print("ERROR TESSERACT:")
    print(e)

import joblib

from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords

# ==================================================
# INICIALIZACION
# ==================================================

app = Flask(__name__)

nltk.download("punkt")
nltk.download("punkt_tab")
nltk.download("stopwords")

nlp = spacy.load("es_core_news_sm")

@app.route("/")
def home():
    return {
        "status": "ok",
        "mensaje": "Asistente Multimodal RH activo"
    }

stop_words = set(
    stopwords.words("spanish")
)

# ==================================================
# MODELO NLP
# ==================================================

modelo_nlp = joblib.load(
    "modelo_nlp.pkl"
)

# ==================================================
# PREPROCESAMIENTO
# ==================================================

def preprocesar(texto):

    texto = texto.lower()

    texto = "".join(
        c for c in unicodedata.normalize(
            "NFD",
            texto
        )
        if unicodedata.category(c) != "Mn"
    )

    tokens = word_tokenize(texto)

    tokens = [
        t for t in tokens
        if t.isalnum()
    ]

    tokens = [
        t for t in tokens
        if t not in stop_words
    ]

    doc = nlp(" ".join(tokens))

    lemmas = [
        token.lemma_
        for token in doc
    ]

    return " ".join(lemmas)

# ==================================================
# OCR
# ==================================================

def extraer_texto_imagen(ruta):

    img = cv2.imread(ruta)

    if img is None:

        raise ValueError(
            "No se pudo leer la imagen"
        )

    gray = cv2.cvtColor(
        img,
        cv2.COLOR_BGR2GRAY
    )

    texto = pytesseract.image_to_string(
        gray,
        lang="spa"
    )

    return texto

# ==================================================
# CLASIFICADOR DOCUMENTAL
# ==================================================

def clasificar_documento(texto):

    texto = texto.lower()

    if "nomina" in texto:
        return "recibo_nomina"

    if "vacaciones" in texto:
        return "solicitud_vacaciones"

    if "ahorro" in texto:
        return "fondo_ahorro"

    if "utilidades" in texto:
        return "utilidades"

    return "documento_desconocido"

# ==================================================
# AGENTE RH
# ==================================================

class AgenteRH:

    def __init__(self):

        self.reglas = {

            (
                "escalamiento",
                "solicitud_vacaciones"
            ):
            "Canalizar solicitud al área de vacaciones.",

            (
                "escalamiento",
                "recibo_nomina"
            ):
            "Canalizar incidencia al área de nómina.",

            (
                "vacaciones_saldo",
                "solicitud_vacaciones"
            ):
            "Consultar saldo antes de aprobar solicitud."
        }

    def razonar(
        self,
        intencion,
        categoria
    ):

        clave = (
            intencion,
            categoria
        )

        return self.reglas.get(
            clave,
            f"Consulta={intencion} Documento={categoria}"
        )

agente = AgenteRH()

# ==================================================
# INTEGRACION
# ==================================================

def analizar_caso(
    consulta,
    categoria_documento
):

    consulta_limpia = preprocesar(
        consulta
    )

    intencion = modelo_nlp.predict(
        [consulta_limpia]
    )[0]

    respuesta = agente.razonar(
        intencion,
        categoria_documento
    )

    return {
        "intencion": intencion,
        "categoria": categoria_documento,
        "respuesta": respuesta
    }

# ==================================================
# ENDPOINTS
# ==================================================

@app.route("/health")
def health():

    return jsonify({
        "status": "ok"
    })

@app.route(
    "/predict-text",
    methods=["POST"]
)
def predict_text():

    try:

        datos = request.get_json()

        texto = datos.get(
            "texto",
            ""
        )

        texto_limpio = preprocesar(
            texto
        )

        intencion = modelo_nlp.predict(
            [texto_limpio]
        )[0]

        return jsonify({
            "success": True,
            "intencion": intencion
        })

    except Exception as e:

        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

@app.route(
    "/predict-document",
    methods=["POST"]
)
def predict_document():

    try:

        archivo = request.files["file"]

        ruta = archivo.filename

        archivo.save(ruta)

        texto = extraer_texto_imagen(
            ruta
        )

        categoria = clasificar_documento(
            texto
        )

        return jsonify({

            "success": True,
            "texto": texto,
            "categoria": categoria

        })

    except Exception as e:

        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

@app.route(
    "/smart-assistant",
    methods=["POST"]
)
def smart_assistant():

    try:

        consulta = request.form.get(
            "consulta"
        )

        categoria = request.form.get(
            "categoria"
        )

        resultado = analizar_caso(
            consulta,
            categoria
        )

        return jsonify(
            resultado
        )

    except Exception as e:

        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

# ==================================================
# MAIN
# ==================================================

if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=5000,
        debug=False,
        use_reloader=False
    )
