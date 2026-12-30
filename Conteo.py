"""
Reconocimiento de piezas de cuero en tiempo real con SAM3.

- Reconoce referencias del catálogo de bolsos, 
cargando las mascaras de cada referencia desde el .json de cada carpeta.

- Si una pieza no existe en ninguno, le asigna una referencia nueva.
- Nunca modifica el catálogo original.
- No realiza tracking ni conteo acumulado.

FLUJO (igual que reconocer_piezas.py, pero con cámara):
  1. Muestra la cámara en vivo SIN correr SAM3.
  2. Espera a que la escena quede quieta (FRAMES_ESTABLES cuadros seguidos).
  3. Captura FRAMES_MUESTRA cuadros, detecta, fusiona la misma pieza entre
     cuadros, agrupa por referencia y consulta los catálogos UNA sola vez.
  4. Imprime UN resumen por escena y congela el resultado en pantalla.
  5. Espera a que haya movimiento (acomodan otras piezas) para volver a armar.
"""

import os
import itertools

import cv2
import numpy as np
import torch
import json

from sam3 import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor

from reconocer_piezas import (
    detectar,
    medir,
    CHECKPOINT_PATH,
    PROMPT,
    UMBRAL,
    UMBRAL_REFERENCIA,
    FACTOR_ZOOM,
    MIN_AREA_PX,
    IOU_MISMA_PIEZA,
)

from auditar_separabilidad import forma_canonica, iou_fisico

from logger_config import logger

# ============================================================
# CONFIGURACION
# ============================================================

CAMARA = 0

PROMPT_PRUEBA = PROMPT
UMBRAL_DETECCION = UMBRAL
UMBRAL_RECONOCIMIENTO = UMBRAL_REFERENCIA

FACTOR_ZOOM_PRUEBA = FACTOR_ZOOM

# Detección de escena quieta (se mide sobre imagen reducida, como en el
# código del video). Si la cámara tiene mucho ruido, sube UMBRAL_MOVIMIENTO.
UMBRAL_MOVIMIENTO = 1.5
FRAMES_ESTABLES = 8         # cuadros seguidos sin movimiento para disparar
FRAMES_MUESTRA = 5          # cuadros que se promedian por escena
INTERVALO_MUESTRA = 2       # cuadros que se saltan entre muestras
FRAMES_MOVIMIENTO = 3       # cuadros seguidos con movimiento para re-armar

# Vamos a recorrer todas las carpetas dentro de Bolsos
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
BOLSOS_DIR = os.path.join(BASE_DIR, "Bolsos")

PALETA = [
    (0, 200, 255),
    (0, 255, 120),
    (255, 120, 0),
    (255, 0, 200),
    (120, 120, 255),
    (0, 255, 255),
    (200, 0, 255),
    (0, 128, 255),
]



# ============================================================
# MOVIMIENTO
# ============================================================

def miniatura_gris(frame):
    """Imagen pequeña en gris para comparar movimiento rápido."""
    return cv2.cvtColor(
        cv2.resize(frame, (184, 120)), cv2.COLOR_BGR2GRAY
    ).astype(np.float32)


def diferencia_movimiento(gris_actual, gris_anterior):
    return float(np.abs(gris_actual - gris_anterior).mean())



# ============================================================
# CARGAR TODOS LOS CATALOGOS DE BOLSOS
# ============================================================

def cargar_catalogo_bolsos(directorio):
    """
    Carga todas las piezas de todos los catálogos dentro de Bolsos.
    No modifica ni guarda ningún archivo.
    """

    catalogo = []

    if not os.path.isdir(directorio):
        print(f"No se encontró la carpeta: {directorio}")
        return catalogo

    for carpeta in os.scandir(directorio):

        if not carpeta.is_dir():
            continue

        ruta_json = os.path.join(carpeta.path, "catalogo.json")

        if not os.path.isfile(ruta_json):
            continue

        try:
            with open(ruta_json, "r", encoding="utf-8") as archivo:
                datos = json.load(archivo)

        except (OSError, json.JSONDecodeError) as e:
            print(f"Error leyendo {ruta_json}: {e}")
            continue

        for pieza in datos.get("referencias", []):

            nombre_mascara = pieza.get("mascara")

            if not nombre_mascara:
                continue

            ruta_mascara = os.path.join(carpeta.path, nombre_mascara)

            mascara = cv2.imread(ruta_mascara, cv2.IMREAD_GRAYSCALE)

            if mascara is None:
                print(f"No se pudo cargar: {ruta_mascara}")
                continue

            forma = forma_canonica(mascara)

            if forma is None:
                continue

            identificador_pieza = os.path.splitext(nombre_mascara)[0].upper()

            catalogo.append({
                "ref": pieza.get("ref", carpeta.name.strip()),
                "pieza": identificador_pieza,
                "forma": forma,
                "mascara": nombre_mascara,
                "directorio": carpeta.path
            })

    print(f"\nMuestras cargadas desde Bolsos: {len(catalogo)}")

    return catalogo


# ============================================================
# BUSCAR MEJOR COINCIDENCIA
# ============================================================

def buscar_mejor_coincidencia(forma, catalogo):

    mejor_pieza = None
    mejor_similitud = 0.0

    for muestra in catalogo:

        similitud = iou_fisico(forma, muestra["forma"])

        if similitud > mejor_similitud:
            mejor_similitud = similitud
            mejor_pieza = muestra

    if mejor_pieza is None:
        return None, None, mejor_similitud

    return (
        mejor_pieza["ref"],
        mejor_pieza["pieza"],
        mejor_similitud
    )


# ============================================================
# RECONOCER O CREAR REFERENCIA
# ============================================================

def reconocer_referencia(forma, catalogo_bolsos):

    if forma is None:
        return "NUEVA-REF", None, None, 0.0, True

    ref, pieza, similitud = buscar_mejor_coincidencia(
        forma,
        catalogo_bolsos
    )

    if ref is not None and similitud >= UMBRAL_RECONOCIMIENTO:

        etiqueta = f"{pieza} de {ref}"

        return etiqueta, ref, pieza, similitud, False

    return "NUEVA-REF", None, None, similitud, True


# ============================================================
# PROCESAR UNA ESCENA QUIETA
# ============================================================

def procesar_escena(proc, cap, ancho, alto, catalogo_bolsos, detener_evento=None):
    """
    Captura FRAMES_MUESTRA cuadros de la escena quieta, fusiona la misma
    pieza entre cuadros, agrupa por referencia y consulta los catálogos.
    Imprime un único resumen. Devuelve (detecciones, ultimo_cuadro).
    """

    z = FACTOR_ZOOM_PRUEBA
    objetos = []
    ultimo_cuadro = None
    leidos = 0

    for k in range(FRAMES_MUESTRA):

        if detener_evento is not None and detener_evento.is_set():
            return [], ultimo_cuadro

        # saltar cuadros entre muestras (y vaciar el buffer de la cámara)
        for _ in range(INTERVALO_MUESTRA if k > 0 else 0):
            cap.grab()

        ok, cuadro = cap.read()
        if not ok:
            continue

        leidos += 1
        ultimo_cuadro = cuadro

        grande = cv2.resize(cuadro, None, fx=z, fy=z,
                            interpolation=cv2.INTER_CUBIC)

        with torch.inference_mode():
            resultados = detectar(proc, grande, PROMPT_PRUEBA, UMBRAL_DETECCION)

        for m, score in resultados:

            chico = cv2.resize(m.astype(np.uint8), (ancho, alto),
                               interpolation=cv2.INTER_NEAREST) > 0
            med = medir(chico)

            if med is None or med["area"] < MIN_AREA_PX:
                continue

            # ¿ya vimos esta pieza en otra muestra?
            destino = None
            for o in objetos:
                inter = np.logical_and(chico, o["mascara"]).sum()
                if inter and inter / np.logical_or(chico, o["mascara"]).sum() >= IOU_MISMA_PIEZA:
                    destino = o
                    break

            if destino is None:
                objetos.append({
                    "mascara": chico, "obs": [med], "scores": [score],
                    "mejor_mask": chico, "mejor_score": score,
                })
            else:
                destino["obs"].append(med)
                destino["scores"].append(score)
                if score > destino["mejor_score"]:
                    destino["mejor_mask"] = chico
                    destino["mejor_score"] = score

    if ultimo_cuadro is None:
        return [], None

    # solo piezas vistas en la mayoría de las muestras: lo demás es ruido
    minimo_vistas = max(2, leidos // 2)
    objetos = [o for o in objetos if len(o["obs"]) >= minimo_vistas]

    if not objetos:
        print("\nEscena quieta: no se detectaron piezas.")
        return [], ultimo_cuadro

    # medidas promedio y forma canónica
    for o in objetos:
        o["largo"] = float(np.mean([x["largo"] for x in o["obs"]]))
        o["ancho"] = float(np.mean([x["ancho"] for x in o["obs"]]))
        o["area"] = float(np.mean([x["area"] for x in o["obs"]]))
        o["forma"] = forma_canonica(o["mejor_mask"].astype(np.uint8) * 255)

    objetos = [o for o in objetos if o["forma"] is not None]
    n = len(objetos)

    if n == 0:
        return [], ultimo_cuadro

    # similitud entre piezas y agrupación por enlace simple
    S = np.eye(n)
    for i, j in itertools.combinations(range(n), 2):
        S[i, j] = S[j, i] = iou_fisico(objetos[i]["forma"], objetos[j]["forma"])

    grupo = list(range(n))

    def raiz(a):
        while grupo[a] != a:
            grupo[a] = grupo[grupo[a]]
            a = grupo[a]
        return a

    for i, j in itertools.combinations(range(n), 2):
        if S[i, j] >= UMBRAL_RECONOCIMIENTO:
            ri, rj = raiz(i), raiz(j)
            if ri != rj:
                grupo[max(ri, rj)] = min(ri, rj)

    grupos = {}
    for i in range(n):
        grupos.setdefault(raiz(i), []).append(i)



    # Asignar identificación por grupo
    resumen = []

    for miembros in sorted(grupos.values(), key=lambda g: -len(g)):

        rep = max(miembros, key=lambda i: objetos[i]["mejor_score"])

        etiqueta, ref, pieza_catalogo, sim, nueva = reconocer_referencia(
            objetos[rep]["forma"],
            catalogo_bolsos
        )

        for i in miembros:
            objetos[i]["ref"] = etiqueta
            objetos[i]["etiqueta"] = etiqueta
            objetos[i]["pieza_catalogo"] = pieza_catalogo
            objetos[i]["similitud"] = sim
            objetos[i]["nueva"] = nueva

        resumen.append((etiqueta, len(miembros), sim, nueva))

    # ------------------------------------------------------------
    # UN solo resumen por escena
    # ------------------------------------------------------------

    print("\n" + "=" * 70)
    print(f"ESCENA PROCESADA: {n} piezas, {len(grupos)} identificaciones "
          f"({leidos} cuadros muestreados)")
    print("=" * 70)
    print(f"{'identificacion':<35} {'cant':>5} {'sim':>6}  estado")

    for etiqueta, cant, sim, nueva in sorted(resumen):
        estado = "SIN COINCIDENCIA" if nueva else "RECONOCIDA"
        print(f"{etiqueta:<35} {cant:>5} {sim:>6.2f}  {estado}")

    print(f"\n{'pieza':>6} {'identificacion':<35} {'vistas':>7} {'score':>6}")

    for i, o in enumerate(objetos):
        print(f"{i+1:>6} {o['etiqueta']:<35} "
              f"{len(o['obs']):>7} {np.mean(o['scores']):>6.2f}")

    detecciones = [{
        "mascara": o["mejor_mask"],
        "ref": o["ref"],
        "etiqueta": o["etiqueta"],
        "pieza_catalogo": o["pieza_catalogo"],
        "similitud": o["similitud"],
        "nueva": o["nueva"],
        "score_sam3": float(np.mean(o["scores"])),
    } for o in objetos]

    return detecciones, ultimo_cuadro


# ============================================================
# DIBUJAR RESULTADOS
# ============================================================

def dibujar_resultados(frame, detecciones):

    vista = frame.copy()
    overlay = frame.copy()

    conteo = {}

    for i, pieza in enumerate(detecciones):

        mask = pieza["mascara"]
        ref = pieza["ref"]
        score = pieza["similitud"]
        nueva = pieza["nueva"]

        color = PALETA[i % len(PALETA)]

        overlay[mask] = color

        contornos, _ = cv2.findContours(
            mask.astype(np.uint8),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        cv2.drawContours(vista, contornos, -1, color, 2)

        med = medir(mask)

        if med is not None:

            cx, cy = med["centroide"]

            if nueva:
                texto = f"NUEVA {ref} ({score:.2f})"
            else:
                texto = f"{ref} ({score:.2f})"

            cv2.putText(
                vista,
                texto,
                (int(cx) - 40, int(cy)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2
            )

        conteo[ref] = conteo.get(ref, 0) + 1

    vista = cv2.addWeighted(overlay, 0.25, vista, 0.75, 0)

    total = len(detecciones)

    alto_caja = 55 + 25 * max(len(conteo), 1)
    cv2.rectangle(vista, (10, 10), (420, 10 + alto_caja), (30, 30, 30), -1)

    cv2.putText(
        vista,
        f"PIEZAS DETECTADAS: {total}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    y = 70

    for ref, cantidad in sorted(conteo.items()):

        cv2.putText(
            vista,
            f"{ref}: {cantidad}",
            (20, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1
        )

        y += 25

    return vista


def poner_estado(frame, texto, color=(255, 255, 255)):
    """Texto de estado abajo a la izquierda."""
    vista = frame.copy()
    h = vista.shape[0]
    cv2.rectangle(vista, (10, h - 45), (470, h - 10), (30, 30, 30), -1)
    cv2.putText(vista, texto, (20, h - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return vista

def mostrar_frame(frame, callback_video):
    """
    Envía el fotograma a la interfaz gráfica.
    Si no hay callback, no muestra ninguna ventana.
    """
    if callback_video is not None:
        callback_video(frame)

# ============================================================
# PROGRAMA PRINCIPAL
# ============================================================

def main(callback_resumen=None, callback_video=None, detener_evento=None):

    logger.info("Inicio del módulo de Conteo.")

    print("=" * 60)
    print("RECONOCIMIENTO EN TIEMPO REAL - PLANTACUERO")
    print("=" * 60)

    # --------------------------------------------------------
    # Cargar todos los catálogos de Bolsos
    # --------------------------------------------------------

    print("\nCargando catálogos de bolsos...")

    catalogo_bolsos = cargar_catalogo_bolsos(BOLSOS_DIR)

    print(f"Total de muestras disponibles: {len(catalogo_bolsos)}")

    # --------------------------------------------------------
    # Catálogo de referencias nuevas: se reinicia en cada ejecución
    # (es un catálogo de prueba; el original nunca se toca)
    # --------------------------------------------------------

    #print("\nReiniciando catálogo de referencias nuevas...")

    #if os.path.exists(CATALOGO_NUEVAS_DIR):
    #    shutil.rmtree(CATALOGO_NUEVAS_DIR)

    #os.makedirs(CATALOGO_NUEVAS_DIR, exist_ok=True)


    # --------------------------------------------------------
    # Cargar SAM3
    # --------------------------------------------------------

    print("\nCargando modelo SAM3...")

    modelo = build_sam3_image_model(
        checkpoint_path=CHECKPOINT_PATH,
        load_from_HF=False
    )

    proc = Sam3Processor(
        modelo,
        confidence_threshold=UMBRAL_DETECCION
    )

    print("Modelo cargado correctamente.")
    logger.info("Modelo SAM3 cargado correctamente.")

    # --------------------------------------------------------
    # Abrir cámara
    # --------------------------------------------------------

    print("\nAbriendo cámara...")

    cap = cv2.VideoCapture(CAMARA, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    if not cap.isOpened():
        logger.error(f"No se pudo abrir la cámara. Índice: {CAMARA}")
        raise RuntimeError("No se pudo abrir la cámara.")

    logger.info("Cámara abierta correctamente.")

    ancho = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    alto = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print(f"Resolución de cámara: {ancho}x{alto}")
    print("\nEsperando que la escena quede quieta para capturar...")

    # --------------------------------------------------------
    # Captura: espera escena quieta -> procesa UNA vez -> espera movimiento
    # --------------------------------------------------------

    ESPERANDO, CONGELADO = "esperando", "congelado"
    estado = ESPERANDO

    gris_prev = None
    quietos = 0
    con_movimiento = 0
    vista_congelada = None

    # Conteo acumulado de todas las escenas procesadas
    conteo_acumulado = {}
    escenas_procesadas = 0

    finalizado_correctamente = False

    try:

        while detener_evento is None or not detener_evento.is_set():

            ok, frame = cap.read()

            if not ok:
                print("No se pudo recibir el fotograma.")
                break

            gris = miniatura_gris(frame)
            dif = 0.0 if gris_prev is None else diferencia_movimiento(gris, gris_prev)
            gris_prev = gris

            if estado == ESPERANDO:

                quietos = quietos + 1 if dif < UMBRAL_MOVIMIENTO else 0

                if quietos >= FRAMES_ESTABLES:

                    mostrar_frame(
                        poner_estado(frame, "Procesando...", (0, 255, 255)),
                        callback_video
                    )

                    detecciones, cuadro = procesar_escena(
                        proc, cap, ancho, alto,
                        catalogo_bolsos,
                        detener_evento
                    )


                    # Sumar las piezas detectadas en esta escena
                    escenas_procesadas += 1

                    for pieza in detecciones:
                        ref = pieza["ref"]
                        conteo_acumulado[ref] = (
                            conteo_acumulado.get(ref, 0) + 1
                        )



                    if cuadro is not None:
                        vista_congelada = dibujar_resultados(cuadro, detecciones)
                    else:
                        vista_congelada = frame

                    estado = CONGELADO
                    con_movimiento = 0
                    # descartar cuadros acumulados durante el procesamiento
                    gris_prev = None
                    #print("\nResultado listo. Mueve las piezas para una nueva captura.")

                else:
                    mostrar_frame(
                        poner_estado(
                            frame,
                            f"Esperando quietud {quietos}/{FRAMES_ESTABLES}"
                        ),
                        callback_video
                    )

            else:  # CONGELADO

                con_movimiento = con_movimiento + 1 if dif >= UMBRAL_MOVIMIENTO else 0

                if con_movimiento >= FRAMES_MOVIMIENTO:
                    estado = ESPERANDO
                    quietos = 0
                    vista_congelada = None
                    #print("\nMovimiento detectado. Esperando que la escena quede quieta...")
                    mostrar_frame(
                        poner_estado(frame, "Movimiento... esperando quietud"),
                        callback_video
                    )
                else:
                    mostrar_frame(
                        poner_estado(
                            vista_congelada,
                            "Resultado (mueve piezas para re-capturar)",
                            (0, 255, 120)
                        ),
                        callback_video
                    )
        finalizado_correctamente = True

    except Exception:
        logger.exception(
            "Error inesperado durante la ejecución del módulo de Conteo."
        )
        raise
    
    finally:

        cap.release()

        if finalizado_correctamente:
            logger.info("Módulo de Conteo finalizado correctamente.")
        else:
            logger.warning("Módulo de Conteo finalizado de forma inesperada.")


        print("\n" + "=" * 60)
        print("PRUEBA FINALIZADA")
        print("=" * 60)

        print(f"Escenas procesadas: {escenas_procesadas}")
        print(f"Muestras cargadas del catálogo de bolsos: {len(catalogo_bolsos)}")

        print("\nCONTEO TOTAL POR REFERENCIA")
        print("-" * 40)

        total_piezas = sum(conteo_acumulado.values())

        logger.info("Resumen final del módulo de Conteo:")

        for ref, cantidad in sorted(conteo_acumulado.items()):
            logger.info(f"{ref}: {cantidad}")

        logger.info(f"Total de piezas contabilizadas: {total_piezas}")


        if conteo_acumulado:
            for ref, cantidad in sorted(conteo_acumulado.items()):
                print(f"{ref}: {cantidad}")
        else:
            print("No se contabilizaron piezas.")

        print("-" * 40)
        print(f"TOTAL DE PIEZAS CONTABILIZADAS: {total_piezas}")

        # Enviar resumen a la interfaz gráfica
        if callback_resumen is not None:
            resumen = {
                "conteo": dict(conteo_acumulado),
                "total": total_piezas
            }

            callback_resumen(resumen)

        #print(f"\nCatálogo de nuevas piezas: {CATALOGO_NUEVAS_DIR}")


if __name__ == "__main__":
    main()