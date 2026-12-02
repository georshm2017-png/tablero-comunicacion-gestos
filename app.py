#Paso 1 - importar las librerias correspondientes y descargar el modelo
!pip install -q mediapipe gradio opencv-python-headless pandas numpy pillow

import os
import urllib.request

MODELO_PATH = "gesture_recognizer.task"
MODELO_URL = "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task"

if not os.path.exists(MODELO_PATH):
    print("Descargando modelo GestureRecognizer de MediaPipe...")
    urllib.request.urlretrieve(MODELO_URL, MODELO_PATH)
    print("Modelo descargado correctamente.")



import json
import math
import os
import time
import urllib.request
from collections import deque

import cv2
import gradio as gr
import mediapipe as mp
import numpy as np
import pandas as pd
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from PIL import Image, ImageDraw, ImageFont

#asignamos las constantes de configuracion y los umbrales correspondientes

MODELO_PATH = "gesture_recognizer.task"
MODELO_URL = "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task"

UMBRAL_CONFIANZA_GESTO = 0.55       # Confianza mínima de MediaPipe (0.0 a 1.0)
FRAMES_CONFIRMACION = 15            # Tamaño de la cola (deque) para gesto sostenido
PORCENTAJE_ESTABILIDAD = 0.80       # 80% de los frames de la cola deben coincidir
TIEMPO_ENFRIAMIENTO_SEG = 1.6       # Pausa tras confirmar para no repetir por accidente
FACTOR_DISTANCIA_MAXIMA = 0.45      # Ignora manos de fondo mucho más pequeñas que la calibrada
UMBRAL_ZONA_MUERTA_REL = 0.35       # Zona neutra central en el modo alternativo por cuadrantes
ARCHIVO_JSON_METRICAS = "metricas_tablero_comunicacion.json"

# Descarga automática del modelo si se ejecuta en un entorno limpio (ej. Hugging Face)
if not os.path.exists(MODELO_PATH):
    urllib.request.urlretrieve(MODELO_URL, MODELO_PATH)


#Creamos la clase principal con las 3 estructuras de los datos

class TableroComunicacion:
    def __init__(self):
        # estructura 1: DICCIONARIO (dict)
        # Mapea cada gesto de MediaPipe a sus metadatos y frase customizable en O(1).
        self.diccionario_gestos = {
            "Open_Palm": {
                "id": 1,
                "titulo": "Agua",
                "nombre_es": "mano abierta",
                "frase": "Quiero agua",
                "cuadrante": 0,
            },
            "Thumb_Up": {
                "id": 2,
                "titulo": "Sí",
                "nombre_es": "pulgar arriba",
                "frase": "Sí, por favor",
                "cuadrante": 1,
            },
            "Thumb_Down": {
                "id": 3,
                "titulo": "No",
                "nombre_es": "pulgar abajo",
                "frase": "No, gracias",
                "cuadrante": 2,
            },
            "Victory": {
                "id": 4,
                "titulo": "Baño",
                "nombre_es": "victoria",
                "frase": "Necesito ir al baño",
                "cuadrante": 3,
            },
        }

        # Mapeo inverso cuadrante -> gesto para el modo de control alternativo
        self.cuadrante_a_gesto = {
            0: "Open_Palm",
            1: "Thumb_Up",
            2: "Thumb_Down",
            3: "Victory",
        }

        # estructura 2: COLA 
      
        self.cola_confirmacion = deque(maxlen=FRAMES_CONFIRMACION)

        # Cola auxiliar para suavizar la posición (x, y) de la mano en modo cuadrantes
        self.cola_suavizado_xy = deque(maxlen=6)

        # estructura 3: PILA (list usada como Stack LIFO)
      
        self.pila_historial = []

        # Variables de calibración y sesión
        self.escala_mano_calibrada = None
        self.muestras_calibracion = []
        self.inicio_sesion = time.time()
        self.inicio_intento = None
        self.gesto_en_progreso = None
        self.ultimo_confirmado_ts = 0.0
        self.registros_numericos = []  # Solo números (sin fotos ni video)

    def actualizar_frases_cuidador(self, f_agua, f_si, f_no, f_bano):
        """Permite al cuidador personalizar las frases en tiempo real."""
        if f_agua.strip():
            self.diccionario_gestos["Open_Palm"]["frase"] = f_agua.strip()
        if f_si.strip():
            self.diccionario_gestos["Thumb_Up"]["frase"] = f_si.strip()
        if f_no.strip():
            self.diccionario_gestos["Thumb_Down"]["frase"] = f_no.strip()
        if f_bano.strip():
            self.diccionario_gestos["Victory"]["frase"] = f_bano.strip()

    def reiniciar_calibracion(self):
        self.escala_mano_calibrada = None
        self.muestras_calibracion.clear()
        self.cola_confirmacion.clear()
        return "Calibración reiniciada. Muestre su mano frente a la cámara."

    def deshacer_ultima_frase(self):
        """Operación POP sobre la pila de historial."""
        if self.pila_historial:
            eliminada = self.pila_historial.pop()
            if self.registros_numericos:
                self.registros_numericos.pop()
            return f"Se deshizo: '{eliminada}'"
        return "La pila de historial ya está vacía."

    def calcular_escala_mano(self, landmarks):
        """
        Calcula la distancia euclidiana normalizada entre la muñeca (0)
        y la base del dedo medio (9). Sirve para calibrar distancia y tamaño.
        """
        muneca = landmarks[0]
        base_medio = landmarks[9]
        return math.hypot(muneca.x - base_medio.x, muneca.y - base_medio.y)

    def detectar_por_cuadrante(self, x_norm, y_norm, escala_actual):
        """Segundo modo de control accesible: selecciona según la zona de la mano."""
        radio_muerto = min(0.18, max(0.06, escala_actual * UMBRAL_ZONA_MUERTA_REL))
        dx = x_norm - 0.5
        dy = y_norm - 0.5

        if abs(dx) < radio_muerto and abs(dy) < radio_muerto:
            return None

        if dx < 0 and dy < 0:
            return self.cuadrante_a_gesto[0]  # Arriba-Izquierda: Agua
        elif dx >= 0 and dy < 0:
            return self.cuadrante_a_gesto[1]  # Arriba-Derecha: Sí
        elif dx < 0 and dy >= 0:
            return self.cuadrante_a_gesto[2]  # Abajo-Izquierda: No
        else:
            return self.cuadrante_a_gesto[3]  # Abajo-Derecha: Baño

    def registrar_confirmacion(self, gesto_clave, modo_id, escala_actual, confianza):
        """Apila la frase y guarda únicamente métricas numéricas de la sesión."""
        info = self.diccionario_gestos[gesto_clave]
        ahora = time.time()
        tiempo_sostenido = round(ahora - (self.inicio_intento or ahora), 3)

        # push en la pila de historial
        self.pila_historial.append(info["frase"])

        # Registro estrictamente numérico para DataFrame y JSON
        fila_numerica = {
            "solicitud_num": len(self.registros_numericos) + 1,
            "segundo_sesion": round(ahora - self.inicio_sesion, 2),
            "modo_control_id": modo_id,  # 1 = Gestos, 2 = Cuadrantes
            "gesto_id": info["id"],      # 1 = Agua, 2 = Sí, 3 = No, 4 = Baño
            "tiempo_confirmacion_seg": tiempo_sostenido,
            "confianza_porcentaje": round(confianza * 100, 1),
            "escala_mano_relativa": round(escala_actual, 4),
        }
        self.registros_numericos.append(fila_numerica)

        # limpieza para siguiente elección
        self.cola_confirmacion.clear()
        self.gesto_en_progreso = None
        self.inicio_intento = None
        self.ultimo_confirmado_ts = ahora

    def generar_reporte_datos(self):
        """Construye el DataFrame de Pandas, exporta JSON numérico y responde pregunta útil."""
        if not self.registros_numericos:
            df_vacio = pd.DataFrame(
                columns=[
                    "solicitud_num",
                    "segundo_sesion",
                    "modo_control_id",
                    "gesto_id",
                    "tiempo_confirmacion_seg",
                    "confianza_porcentaje",
                    "escala_mano_relativa",
                ]
            )
            return df_vacio, None, "Aún no hay solicitudes confirmadas en esta sesión."

        df = pd.DataFrame(self.registros_numericos)

        # Diccionario numérico de resumen para el JSON (solo números, cero imágenes)
        id_a_titulo = {v["id"]: v["titulo"] for v in self.diccionario_gestos.values()}
        conteos = df["gesto_id"].value_counts()
        mas_frecuente_id = int(conteos.index[0])
        promedio_tiempo = round(float(df["tiempo_confirmacion_seg"].mean()), 2)

        resumen_json = {
            "total_solicitudes": int(len(df)),
            "necesidad_mas_frecuente_id": mas_frecuente_id,
            "tiempo_promedio_confirmacion_seg": promedio_tiempo,
            "escala_calibracion_usuario": round(float(self.escala_mano_calibrada or 0.0), 4),
            "conteo_por_gesto_id": {str(int(k)): int(v) for k, v in conteos.items()},
            "registros_sesion": self.registros_numericos,
        }

        with open(ARCHIVO_JSON_METRICAS, "w", encoding="utf-8") as f:
            json.dump(resumen_json, f, indent=2)

        analisis_texto = (
            f"Pregunta útil: ¿Qué necesita más el usuario y qué tan rápido logra comunicarlo?\n"
            f"• Necesidad más solicitada: {id_a_titulo[mas_frecuente_id]} (ID {mas_frecuente_id}, "
            f"{int(conteos.iloc[0])} veces).\n"
            f"• Tiempo promedio para confirmar un gesto: {promedio_tiempo} segundos.\n"
            f"• Total de comunicaciones registradas: {len(df)} (guardadas en {ARCHIVO_JSON_METRICAS})."
        )
        return df, ARCHIVO_JSON_METRICAS, analisis_texto


#iniciar el mediapipe gesture recognizer y estado global
base_options = python.BaseOptions(model_asset_path=MODELO_PATH)
options = vision.GestureRecognizerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.IMAGE,
    num_hands=1,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5,
)
recognizer = vision.GestureRecognizer.create_from_options(options)
estado = TableroComunicacion()

# 4. RENDERIZADO VISUAL DEL TABLERO (ESTILO MOCKUP PROYECTO 9) generacion visual del tablero tipo mockup del proyecto correspondiente

def cargar_fuente(tamano):
    rutas = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]
    for ruta in rutas:
        if os.path.exists(ruta):
            return ImageFont.truetype(ruta, tamano)
    return ImageFont.load_default()


FONT_TITULO = cargar_fuente(26)
FONT_TARJETA = cargar_fuente(24)
FONT_ESTADO = cargar_fuente(18)
FONT_BANNER = cargar_fuente(28)
FONT_MINI = cargar_fuente(15)


def dibujar_tablero_ui(frame_camara, gesto_activo, progreso, texto_estado_gesto, en_cooldown):
    """Combina la vista de cámara con el tablero visual de 4 tarjetas."""
    cam_resized = cv2.resize(frame_camara, (480, 540))
    canvas = Image.new("RGB", (1000, 540), (15, 23, 42))
    canvas.paste(Image.fromarray(cam_resized), (0, 0))
    draw = ImageDraw.Draw(canvas)

    # Título superior derecho
    draw.text((740, 32), "¿Qué necesita?", fill=(248, 250, 252), font=FONT_TITULO, anchor="mm")

    # Coordenadas de las 4 tarjetas (2x2)
    tarjetas = [
        ("Open_Palm", 510, 68, 730, 223),
        ("Thumb_Up", 750, 68, 970, 223),
        ("Thumb_Down", 510, 240, 730, 395),
        ("Victory", 750, 240, 970, 395),
    ]

    for clave, x0, y0, x1, y1 in tarjetas:
        info = estado.diccionario_gestos[clave]
        es_activa = gesto_activo == clave
        borde_color = (250, 204, 21) if es_activa else (51, 65, 85)
        grosor = 4 if es_activa else 2

        draw.rounded_rectangle([x0, y0, x1, y1], radius=16, fill=(30, 41, 59), outline=borde_color, width=grosor)

        cx = (x0 + x1) // 2
        draw.text((cx, y0 + 26), info["titulo"], fill=(248, 250, 252), font=FONT_TARJETA, anchor="mm")

        # Dibujo de iconos vectoriales limpios (igual al mockup)
        if clave == "Open_Palm":  # Vaso con agua
            draw.polygon([(cx - 24, y0 + 55), (cx + 24, y0 + 55), (cx + 18, y0 + 125), (cx - 18, y0 + 125)], outline=(148, 163, 184), width=3)
            draw.polygon([(cx - 20, y0 + 82), (cx + 20, y0 + 82), (cx + 17, y0 + 123), (cx - 17, y0 + 123)], fill=(59, 130, 246))
        elif clave == "Thumb_Up":  # Chulo verde (Sí)
            draw.line([(cx - 26, y0 + 92), (cx - 6, y0 + 114), (cx + 28, y0 + 68)], fill=(34, 197, 94), width=9)
        elif clave == "Thumb_Down":  # Equis roja (No)
            draw.line([(cx - 22, y0 + 68), (cx + 22, y0 + 114)], fill=(239, 68, 68), width=9)
            draw.line([(cx + 22, y0 + 68), (cx - 22, y0 + 114)], fill=(239, 68, 68), width=9)
        elif clave == "Victory":  # Puerta con manija amarilla (Baño)
            draw.rounded_rectangle([cx - 22, y0 + 55, cx + 22, y0 + 125], radius=6, outline=(148, 163, 184), width=3)
            draw.ellipse([cx + 8, y0 + 87, cx + 16, y0 + 95], fill=(250, 204, 21))

        # Barra de progreso de gesto sostenido dentro de la tarjeta activa
        if es_activa and progreso > 0:
            ancho_barra = int((x1 - x0 - 24) * min(1.0, progreso))
            draw.rectangle([x0 + 12, y1 - 14, x0 + 12 + ancho_barra, y1 - 8], fill=(250, 204, 21))

    # Subtítulo de gesto detectado
    draw.text((740, 420), texto_estado_gesto, fill=(203, 213, 225), font=FONT_ESTADO, anchor="mm")

    # Banner inferior con el tope de la PILA de historial
    frase_actual = estado.pila_historial[-1] if estado.pila_historial else "Sostenga un gesto para hablar"
    color_banner = (250, 204, 21) if estado.pila_historial else (51, 65, 85)
    color_texto_banner = (15, 23, 42) if estado.pila_historial else (226, 232, 240)

    if en_cooldown and estado.pila_historial:
        color_banner = (74, 222, 128)  # Verde suave breve al confirmar

    draw.rounded_rectangle([510, 446, 970, 514], radius=16, fill=color_banner)
    draw.text((740, 480), frase_actual, fill=color_texto_banner, font=FONT_BANNER, anchor="mm")

    return np.array(canvas)


# 5. funcion para el procesamiento de cada fotograma

def procesar_frame(frame, modo_control, f_agua, f_si, f_no, f_bano):
    if frame is None:
        return np.zeros((540, 1000, 3), dtype=np.uint8), "Esperando cámara..."

    estado.actualizar_frases_cuidador(f_agua, f_si, f_no, f_bano)

    # Efecto espejo para que el usuario se vea de forma natural
    frame_rgb = cv2.flip(frame, 1)
    h, w, _ = frame_rgb.shape
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
    resultado = recognizer.recognize(mp_image)

    gesto_detectado = None
    confianza = 0.0
    escala_actual = 0.0
    texto_estado = "Gesto: esperando mano..."
    en_cooldown = (time.time() - estado.ultimo_confirmado_ts) < TIEMPO_ENFRIAMIENTO_SEG
    modo_id = 1 if "Gestos" in modo_control else 2

    if resultado.hand_landmarks:
        landmarks = resultado.hand_landmarks[0]
        escala_actual = estado.calcular_escala_mano(landmarks)

        # Calibración automática inicial con las primeras 10 muestras válidas
        if estado.escala_mano_calibrada is None:
            estado.muestras_calibracion.append(escala_actual)
            if len(estado.muestras_calibracion) >= 10:
                estado.escala_mano_calibrada = float(np.mean(estado.muestras_calibracion))

        # Dibujar los 21 puntos de la mano sobre el video
        for lm in landmarks:
            cx, cy = int(lm.x * w), int(lm.y * h)
            cv2.circle(frame_rgb, (cx, cy), 5, (250, 204, 21), -1)

        # Verificar que la mano esté dentro del rango calibrado (evita manos lejanas de fondo)
        mano_en_rango = True
        if estado.escala_mano_calibrada is not None:
            if escala_actual < estado.escala_mano_calibrada * FACTOR_DISTANCIA_MAXIMA:
                mano_en_rango = False
                texto_estado = "Acerque su mano al rango calibrado"

        if mano_en_rango and not en_cooldown:
            if modo_id == 1 and resultado.gestures:
                top_gesto = resultado.gestures[0][0]
                if top_gesto.score >= UMBRAL_CONFIANZA_GESTO and top_gesto.category_name in estado.diccionario_gestos:
                    gesto_detectado = top_gesto.category_name
                    confianza = top_gesto.score
            elif modo_id == 2:
                # Modo alternativo: posición del centro de la palma suavizada con deque
                estado.cola_suavizado_xy.append((landmarks[9].x, landmarks[9].y))
                x_prom = sum(p[0] for p in estado.cola_suavizado_xy) / len(estado.cola_suavizado_xy)
                y_prom = sum(p[1] for p in estado.cola_suavizado_xy) / len(estado.cola_suavizado_xy)
                gesto_detectado = estado.detectar_por_cuadrante(x_prom, y_prom, escala_actual)
                confianza = 1.0 if gesto_detectado else 0.0

                # Dibujar guías de cuadrantes en la vista de cámara
                cv2.line(frame_rgb, (w // 2, 0), (w // 2, h), (100, 116, 139), 2)
                cv2.line(frame_rgb, (0, h // 2), (w, h // 2), (100, 116, 139), 2)
    else:
        # Si retira la mano, se vacía suavemente la cola sin castigo
        if len(estado.cola_confirmacion) > 0:
            estado.cola_confirmacion.popleft()

    # Gestión de la COLA (deque) para confirmar gesto sostenido
    progreso = 0.0
    if not en_cooldown:
        estado.cola_confirmacion.append(gesto_detectado)
        if gesto_detectado is not None:
            if estado.gesto_en_progreso != gesto_detectado:
                estado.gesto_en_progreso = gesto_detectado
                estado.inicio_intento = time.time()

            coincidencias = estado.cola_confirmacion.count(gesto_detectado)
            objetivo = int(FRAMES_CONFIRMACION * PORCENTAJE_ESTABILIDAD)
            progreso = coincidencias / max(1, objetivo)
            nombre_es = estado.diccionario_gestos[gesto_detectado]["nombre_es"]
            texto_estado = f"Gesto: {nombre_es} ({min(100, int(progreso * 100))}%)"

            if len(estado.cola_confirmacion) >= objetivo and coincidencias >= objetivo:
                estado.registrar_confirmacion(gesto_detectado, modo_id, escala_actual, confianza)
                texto_estado = "¡Comunicación confirmada!"
                progreso = 1.0
    else:
        texto_estado = "¡Frase enviada!"

    # Etiqueta de calibración en la cámara
    cal_txt = (
        f"Calibrado (escala: {estado.escala_mano_calibrada:.2f})"
        if estado.escala_mano_calibrada
        else f"Calibrando... ({len(estado.muestras_calibracion)}/10)"
    )
    cv2.putText(frame_rgb, cal_txt, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (74, 222, 128), 2)

    imagen_final = dibujar_tablero_ui(frame_rgb, gesto_detectado, progreso, texto_estado, en_cooldown)

    # Historial formateado desde la PILA (del más reciente al más antiguo)
    if estado.pila_historial:
        historial_str = "\n".join(
            [f"{len(estado.pila_historial) - i}. {frase}" for i, frase in enumerate(reversed(estado.pila_historial[-5:]))]
        )
    else:
        historial_str = "Sin frases confirmadas aún."

    return imagen_final, historial_str


# 6. interfaz de gradio

with gr.Blocks(title="Tablero de Comunicación - Proyecto 9", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        "# Tablero de Comunicación Accesible (Proyecto 9)\n"
        "Sostenga un gesto frente a la cámara (**Mano abierta** = Agua, **Pulgar arriba** = Sí, "
        "**Pulgar abajo** = No, **Victoria** = Baño) para comunicar su necesidad."
    )

    with gr.Row():
        with gr.Column(scale=1):
            camara = gr.Image(sources=["webcam"], streaming=True, type="numpy", label="Entrada de Cámara")
            modo_control = gr.Radio(
                choices=[
                    "1. Gestos de mano (GestureRecognizer)",
                    "2. Posición en cuadrantes (Control alternativo)",
                ],
                value="1. Gestos de mano (GestureRecognizer)",
                label="Forma de control accesible",
            )
            with gr.Row():
                btn_calibrar = gr.Button("Recalibrar distancia de mano")
                btn_deshacer = gr.Button("Deshacer última frase (Pop Pila)")
            estado_accion = gr.Textbox(label="Estado del sistema", interactive=False)

        with gr.Column(scale=2):
            tablero_salida = gr.Image(label="Tablero de Comunicación en Vivo")
            historial_box = gr.Textbox(label="Pila de historial reciente (últimas 5 frases)", lines=4, interactive=False)

    with gr.Accordion("Configuración del cuidador (Editar frases)", open=False):
        with gr.Row():
            txt_agua = gr.Textbox(value="Quiero agua", label="Frase Mano Abierta (Agua)")
            txt_si = gr.Textbox(value="Sí, por favor", label="Frase Pulgar Arriba (Sí)")
            txt_no = gr.Textbox(value="No, gracias", label="Frase Pulgar Abajo (No)")
            txt_bano = gr.Textbox(value="Necesito ir al baño", label="Frase Victoria (Baño)")

    with gr.Accordion("Métricas de Sesión y Análisis de Datos (Solo números, sin fotos)", open=True):
        btn_metricas = gr.Button("Generar DataFrame y exportar JSON de métricas", variant="primary")
        resumen_analisis = gr.Textbox(label="Análisis para el cuidador", lines=4, interactive=False)
        tabla_df = gr.Dataframe(label="DataFrame de la sesión (solo datos numéricos)")
        archivo_json = gr.File(label="Descargar métricas en JSON")

    # Eventos en tiempo real y botones
    camara.stream(
        fn=procesar_frame,
        inputs=[camara, modo_control, txt_agua, txt_si, txt_no, txt_bano],
        outputs=[tablero_salida, historial_box],
        stream_every=0.08,
    )
    btn_calibrar.click(fn=estado.reiniciar_calibracion, outputs=estado_accion)
    btn_deshacer.click(fn=estado.deshacer_ultima_frase, outputs=estado_accion)
    btn_metricas.click(fn=estado.generar_reporte_datos, outputs=[tabla_df, archivo_json, resumen_analisis])

if __name__ == "__main__":
    demo.launch(share=True)
