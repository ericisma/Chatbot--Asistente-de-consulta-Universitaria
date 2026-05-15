import streamlit as st
import json
import nltk
import re
import unicodedata
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# =========================
# NLTK SETUP (OPTIMIZADO CON CACHÉ)
# =========================
@st.cache_resource
def cargar_recursos_nlp():
    # quiet=True evita saturar la consola en cada rerun
    nltk.download("punkt", quiet=True)
    nltk.download("stopwords", quiet=True)
    from nltk.corpus import stopwords
    # Carga las stopwords en español y las devuelve como un set para búsquedas rápidas
    # "de", "la", "que", "el", "en", "y", "a", "los", "como", "para", tiene,  etc
    return set(stopwords.words("spanish")) 

palabras_vacias = cargar_recursos_nlp()

# =========================
# CARGAR JSON CON MANEJO DE ERRORES
# =========================
try:
    with open("datos.json", "r", encoding="utf-8") as f:
        data = json.load(f)
except FileNotFoundError:
    st.error("❌ No se encontró 'datos.json'. Colocá el archivo en la misma carpeta del script.")
    st.stop()
except json.JSONDecodeError as e:
    st.error(f"❌ Formato JSON inválido: {e}")
    st.stop()

st.title("🤖 Asistente Virtual - Lic. en Sistemas de Información")

# =========================
# ESTADO DE SESIÓN
# =========================
if "categoria" not in st.session_state:
    st.session_state.categoria = None
if "opcion" not in st.session_state:
    st.session_state.opcion = None


# =========================
# PREPROCESAMIENTO NLP
# =========================
def preprocesar(texto):
    #  pasa todo a minúsculas
    texto = texto.lower()
    
    #  quita los acentos (á -> a, é -> e, etc.)
    texto = unicodedata.normalize('NFD', texto)
    texto = ''.join(c for c in texto if not unicodedata.combining(c))
    
    #  quita los caracteres especiales (!?¿¡', ., etc.)
    texto = re.sub(r'[^\w\s]', '', texto)
    
    #  Normalizar espacios
    texto = re.sub(r'\s+', ' ', texto).strip()
    
    if not texto:
        return ""
    
    ## Limpia la cadena y deja solo las palabras importantes
    tokens = nltk.word_tokenize(texto)   # Divide el texto en partes (tokens)    
    # Elimina palabras vacías y tokens no alfanuméricos  
    # isalnum: verifica solo letras y números, sin signos de puntuación ni caracteres especiales         
    tokens = [t for t in tokens if t.isalnum() and t not in palabras_vacias] 
    # Une los tokens de nuevo en una cadena 
    return " ".join(tokens)


# =========================
# BUSQUEDA POR CATEGORIA (LOCAL)
# =========================
def buscar_en_categoria(user_input, categoria):
    user_norm = preprocesar(user_input)         # Limpia el texto del usuario
    if not user_norm:                           # Si el texto quedó vacío  no hace nada
        return None

    # Solo extrae preguntas de la categoría actual
    textos = []
    opciones = categoria["opciones"]

    for op in opciones:
        textos.append(preprocesar(op["texto"]))

    if not textos:
        return None

    textos.append(user_norm)

    try:
        vectorizacion = TfidfVectorizer()
        matriz_Simil = vectorizacion.fit_transform(textos)  # Convierte texto en números.

        # Compara SOLO con las opciones de esta categoría
        similitudes = cosine_similarity(matriz_Simil[-1], matriz_Simil[:-1])  
        idx = similitudes.argmax()   # devuelve el índice de la opción más similar
        score = similitudes[0][idx]  # Guarda el valor de similitud
        print(f"Score de similitud: {score:.2f}") 

        # Umbral mínimo de confianza
        if score >= 0.4:              # verifica si la similitud si es suficientemente alta  
            return opciones[idx]      # devuelve la opción más similar si supera el umbral
    except ValueError:
        return None

    return None

    # Umbral mínimo de confianza (evita respuestas aleatorias)
    #return mejor_opcion if mejor_score >= 0.15 else None


# =========================
# MENU PRINCIPAL
# =========================
if st.session_state.categoria is None:
    st.subheader("📌 Selecciona un tema:")
    cols = st.columns(4)

    for i, cat in enumerate(data["categorias"]):
        with cols[i % 4]:
            if st.button(cat["nombre"], use_container_width=True):
                st.session_state.categoria = cat
                st.session_state.opcion = None
                st.rerun()

# =========================
# SUBMENU
# =========================
elif st.session_state.opcion is None:
    categoria = st.session_state.categoria
    st.subheader(f"{categoria['nombre']}")
    st.write("📌 Preguntas disponibles:")

    for op in categoria["opciones"]:
        st.write(f"**{op['id']} - {op['texto']}**")

    st.divider()

    user_input = st.text_input("✍️ Escribí el número o tu pregunta:")

    if user_input:
        user_input = user_input.strip()

        # 🔢 Selección por ID
        if user_input.isdigit():
            num = int(user_input)
            encontrado = False
            for op in categoria["opciones"]:
                if op["id"] == num:
                    st.session_state.opcion = op
                    encontrado = True
                    st.rerun()
            if not encontrado:
                st.warning(f"⚠️ No existe una opción con el ID `{num}`.")

        # 💬 Búsqueda NLP
        else:
            # CAMBIO AQUÍ: pasamos 'categoria' en vez de 'data'
            resultado = buscar_en_categoria(user_input, categoria)
            
            if resultado:
                st.session_state.opcion = resultado
                st.rerun()
            else:
                st.warning("❌ No encontré una respuesta relacionada en este tema.")

    if st.button("⬅️ Volver"):
        st.session_state.categoria = None
        st.rerun()

# =========================
# RESPUESTA FINAL
# =========================
else:
    st.subheader(" Respuesta:")
    st.success(st.session_state.opcion["respuesta"])

    col1, col2 = st.columns(2)
    with col1:
        if st.button("⬅️ Volver"):
            st.session_state.opcion = None
            st.rerun()
    with col2:
        if st.button("🏠 Inicio"):
            st.session_state.categoria = None
            st.session_state.opcion = None
            st.rerun()

st.markdown(
    """
    <hr style="margin-top: 40px; margin-bottom: 10px;">
    <p style="text-align: center; font-size: 12px;">
        📄 <a href="https://drive.google.com/file/d/194ZWBTIiI_HeYoWp3pKeG6AisCq4SJHk/view?usp=drive_link" target="_blank">
        Ver plan de estudio completo
        </a>
    </p>
    """,
    unsafe_allow_html=True
)