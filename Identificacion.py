"""
Identificación de muestras de una referencia de cuero en tiempo real con SAM3.

- Solicita por consola el identificador de la referencia (prefijo REF-).
- Reconoce primero las piezas del catálogo original.
- Si no encuentra coincidencia, compara con las muestras de la referencia elegida.
- Si tampoco coincide, guarda una nueva muestra Pieza-001.png, Pieza-002.png, etc.
- Conserva las muestras existentes y nunca modifica el catálogo original.

FLUJO:
  1. Muestra la cámara en vivo SIN correr SAM3.
  2. Espera a que la escena quede quieta (FRAMES_ESTABLES cuadros seguidos).
  3. Captura FRAMES_MUESTRA cuadros, detecta, fusiona la misma pieza entre
     cuadros, agrupa por referencia y consulta los catálogos UNA sola vez.
  4. Imprime UN resumen por escena y congela el resultado en pantalla.
  5. Espera a que haya movimiento (acomodan otras piezas) para volver a armar.
"""

import os
import re
import json
import itertools

import cv2
import numpy as np
import torch

from logger_config import logger

from sam3 import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor

from reconocer_piezas import (
    detectar,
    medir,
    cargar_catalogo,
    CHECKPOINT_PATH,
    CATALOGO_DIR,
    PROMPT,
    UMBRAL,
    UMBRAL_REFERENCIA,
    FACTOR_ZOOM,
    MIN_AREA_PX,
    IOU_MISMA_PIEZA,
)

from auditar_separabilidad import forma_canonica, iou_fisico


# ============================================================
# CONFIGURACION
# ============================================================

CAMARA = 0

PROMPT_PRUEBA = PROMPT
UMBRAL_DETECCION = UMBRAL
UMBRAL_RECONOCIMIENTO = UMBRAL_REFERENCIA

FACTOR_ZOOM_PRUEBA = FACTOR_ZOOM

# Detección de escena quieta (se mide sobre imagen reducida, como en el
# código del video). Si la cámara tiene mucho ruido, se sube UMBRAL_MOVIMIENTO.
UMBRAL_MOVIMIENTO = 1.5
FRAMES_ESTABLES = 8         # cuadros seguidos sin movimiento para disparar
FRAMES_MUESTRA = 5          # cuadros que se promedian por escena
INTERVALO_MUESTRA = 2       # cuadros que se saltan entre muestras
FRAMES_MOVIMIENTO = 3       # cuadros seguidos con movimiento para re-armar

# La carpeta REF-... se define al iniciar, después de pedir el identificador.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Carpeta global para almacenar las referencias de bolsos
BOLSOS_DIR = os.path.join(BASE_DIR, "Bolsos")

CATALOGO_REFERENCIA_DIR = None
REF_ACTUAL = None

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
# GUARDAR MUESTRAS DE LA REFERENCIA SELECCIONADA
# ============================================================

def siguiente_nombre_pieza(directorio):
    """Devuelve el siguiente nombre libre: Pieza-001.png, Pieza-002.png..."""
    numeros = []
    if os.path.isdir(directorio):
        for nombre in os.listdir(directorio):
            coincidencia = re.fullmatch(r"Pieza-(\d+)\.png", nombre, re.IGNORECASE)
            if coincidencia:
                numeros.append(int(coincidencia.group(1)))
    return f"Pieza-{max(numeros, default=0) + 1:03d}.png"


def guardar_catalogo_referencia(directorio, catalogo):
    """Guarda las máscaras y el JSON sin sobrescribir muestras existentes."""
    os.makedirs(directorio, exist_ok=True)
    referencias_json = []

    for r in catalogo:
        nombre_mascara = r.get("mascara")
        forma = r.get("forma")

        if forma is not None:
            if not nombre_mascara:
                nombre_mascara = siguiente_nombre_pieza(directorio)
                r["mascara"] = nombre_mascara

            mascara = np.asarray(forma)
            if mascara.dtype == bool:
                mascara = mascara.astype(np.uint8) * 255
            elif mascara.max(initial=0) <= 1:
                mascara = (mascara.astype(np.uint8) * 255)
            else:
                mascara = mascara.astype(np.uint8)

            ruta_mascara = os.path.join(directorio, nombre_mascara)
            if not cv2.imwrite(ruta_mascara, mascara):
                raise IOError(f"No se pudo guardar la máscara: {ruta_mascara}")

        referencias_json.append({
            "ref": r["ref"],
            "mascara": r["mascara"],
            "largo": float(r["largo"]),
            "ancho": float(r["ancho"]),
            "area": float(r["area"]),
            "vistas": int(r.get("vistas", 1)),
        })

    ruta_json = os.path.join(directorio, "catalogo.json")
    temporal = ruta_json + ".tmp"
    with open(temporal, "w", encoding="utf-8") as archivo:
        json.dump({"referencias": referencias_json}, archivo, ensure_ascii=False, indent=4)
    os.replace(temporal, ruta_json)

def buscar_mejor_coincidencia(forma, catalogo):
    """
    Busca la muestra con mayor IoU físico dentro del catálogo.
    Devuelve (referencia, similitud).
    """
    mejor_ref = None
    mejor_sim = 0.0

    for muestra in catalogo:
        forma_catalogo = muestra.get("forma")
        if forma_catalogo is None:
            continue

        similitud = iou_fisico(forma, forma_catalogo)

        if similitud > mejor_sim:
            mejor_sim = similitud
            mejor_ref = muestra.get("ref")

    return mejor_ref, mejor_sim


def reconocer_referencia(forma, med, catalogo_original, catalogo_referencia):
    """
    Busca primero en el catálogo original y luego en las muestras de REF_ACTUAL.
    Si no coincide, agrega una muestra nueva a la referencia seleccionada.
    Devuelve (ref, similitud, es_muestra_referencia, creada_ahora).
    """
    if forma is None:
        return "SIN_REF", 0.0, False, False, "sin forma válida"

    ref_orig, sim_orig = buscar_mejor_coincidencia(forma, catalogo_original)
    if ref_orig is not None and sim_orig >= UMBRAL_RECONOCIMIENTO:
        return ref_orig, sim_orig, False, False, "coincidencia en catálogo original"

    ref_existente, sim_existente = buscar_mejor_coincidencia(forma, catalogo_referencia)
    if ref_existente is not None and sim_existente >= UMBRAL_RECONOCIMIENTO:
        # Las muestras de esta carpeta comparten el mismo identificador lógico.
        for muestra in catalogo_referencia:
            if muestra["ref"] == REF_ACTUAL:
                similitud = iou_fisico(forma, muestra["forma"])
                if similitud >= UMBRAL_RECONOCIMIENTO:
                    muestra["vistas"] = muestra.get("vistas", 1) + 1
        return REF_ACTUAL, sim_existente, True, False, "coincidencia en muestras de la referencia"

    catalogo_referencia.append({
        "ref": REF_ACTUAL,
        "mascara": None,
        "forma": forma,
        "largo": float(med["largo"]),
        "ancho": float(med["ancho"]),
        "area": float(med["area"]),
        "vistas": 1,
    })
    return REF_ACTUAL, max(sim_orig, sim_existente), True, True, "muestra nueva"


# ============================================================
# PROCESAR UNA ESCENA QUIETA
# ============================================================

def procesar_escena(proc, cap, ancho, alto, catalogo_original, catalogo_referencia):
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
        return [], None, []

    # solo piezas vistas en la mayoría de las muestras: lo demás es ruido
    minimo_vistas = max(2, leidos // 2)
    objetos = [o for o in objetos if len(o["obs"]) >= minimo_vistas]

    if not objetos:
        print("\nEscena quieta: no se detectaron piezas.")
        return [], ultimo_cuadro, []

    # medidas promedio y forma canónica
    for o in objetos:
        o["largo"] = float(np.mean([x["largo"] for x in o["obs"]]))
        o["ancho"] = float(np.mean([x["ancho"] for x in o["obs"]]))
        o["area"] = float(np.mean([x["area"] for x in o["obs"]]))
        o["forma"] = forma_canonica(o["mejor_mask"].astype(np.uint8) * 255)

    objetos = [o for o in objetos if o["forma"] is not None]
    n = len(objetos)

    if n == 0:
        return [], ultimo_cuadro, []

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

    # asignar referencia por grupo (representante = mejor score)
    nuevas_creadas = []
    resumen = []

    for miembros in sorted(grupos.values(), key=lambda g: -len(g)):

        rep = max(miembros, key=lambda i: objetos[i]["mejor_score"])

        ref, sim, nueva, creada, detalle = reconocer_referencia(
            objetos[rep]["forma"],
            {"largo": objetos[rep]["largo"],
             "ancho": objetos[rep]["ancho"],
             "area": objetos[rep]["area"]},
            catalogo_original,
            catalogo_referencia,
        )

        if creada:
            nuevas_creadas.append(ref)
    

        for i in miembros:
            objetos[i]["ref"] = ref
            objetos[i]["similitud"] = sim
            objetos[i]["nueva"] = nueva
            objetos[i]["creada"] = creada

        #resumen.append((ref, len(miembros), sim, nueva, creada, detalle))

    # Guardar el catálogo de esta referencia si se agregó o actualizó alguna muestra.
    if catalogo_referencia:
        guardar_catalogo_referencia(CATALOGO_REFERENCIA_DIR, catalogo_referencia)




    # Preparar resultados de la escena para el resumen final
    resumen_escena = []

    for i, o in enumerate(objetos, start=1):

        pieza = f"PIEZA-{i:03d}"

        if o["creada"]:
            estado = "MUESTRA GUARDADA"
        elif o["nueva"]:
            estado = "MUESTRA EXISTENTE"
        else:
            estado = "CATALOGO ORIGINAL"

        resumen_escena.append({
            "pieza": pieza,
            "similitud": o["similitud"],
            "largo": o["largo"],
            "ancho": o["ancho"],
            "area": o["area"],
            "score": float(np.mean(o["scores"])),
            "estado": estado
        })

    detecciones = [{
        "mascara": o["mejor_mask"],
        "ref": o["ref"],
        "similitud": o["similitud"],
        "nueva": o["nueva"],
        "score_sam3": float(np.mean(o["scores"])),
    } for o in objetos]

    return detecciones, ultimo_cuadro, resumen_escena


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


# ============================================================
# PROGRAMA PRINCIPAL
# ============================================================

def main(identificador, mostrar_frame, detener_evento, mostrar_resultado=None):

    logger.info("Inicio del módulo de Identificación.") #Registra que el usuario inicio el modulo

    print("=" * 60)
    print("IDENTIFICACION EN TIEMPO REAL - PLANTACUERO")
    print("=" * 60)

    global CATALOGO_REFERENCIA_DIR, REF_ACTUAL

    # --------------------------------------------------------
    # Seleccionar referencia que se va a identificar
    # --------------------------------------------------------

    identificador = identificador.strip().upper()

    if identificador.startswith("REF-"):
        identificador = identificador[4:]

    if not identificador or not re.fullmatch(r"[A-Z0-9_-]+", identificador):
        logger.warning("Identificador de referencia no válido.")
        raise ValueError("Identificador no válido.")

    REF_ACTUAL = f"REF-{identificador}"
    logger.info(f"Referencia seleccionada: {REF_ACTUAL}")


    # Crear carpeta global de bolsos si no existe
    os.makedirs(BOLSOS_DIR, exist_ok=True)

    # Crear carpeta individual para la referencia seleccionada
    CATALOGO_REFERENCIA_DIR = os.path.join(BOLSOS_DIR, REF_ACTUAL)
    os.makedirs(CATALOGO_REFERENCIA_DIR, exist_ok=True)

    print(f"\nReferencia seleccionada: {REF_ACTUAL}")
    print(f"Carpeta de muestras: {CATALOGO_REFERENCIA_DIR}")

    # --------------------------------------------------------
    # Cargar catálogos
    # --------------------------------------------------------

    print("\nCargando catálogo original...")
    logger.info("Cargando catálogo original.")

    catalogo_original = cargar_catalogo(CATALOGO_DIR)

    print(f"Referencias originales: {len(catalogo_original)}")
    logger.info(
    f"Catálogo original cargado. Total de referencias: {len(catalogo_original)}"
    )

    #print(f"\nCargando muestras existentes de {REF_ACTUAL}...")
    catalogo_referencia = cargar_catalogo(CATALOGO_REFERENCIA_DIR)
    logger.info(
    f"Catálogo de muestras de {REF_ACTUAL} cargado. "
    f"Total de muestras: {len(catalogo_referencia)}"
    )

    #print(f"Muestras existentes: {len(catalogo_referencia)}")
    
    print(f"\nMuestras existentes cargadas de {REF_ACTUAL}: {len(catalogo_referencia)}")

    #print("Las muestras anteriores se conservarán.")




    # --------------------------------------------------------
    # Cargar SAM3
    # --------------------------------------------------------

    print("\nCargando modelo SAM3...")
    logger.info("Iniciando carga del modelo SAM3.")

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

    ancho = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    alto = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print(f"Resolución de cámara: {ancho}x{alto}")
    logger.info(
    f"Cámara abierta correctamente. Resolución: {ancho}x{alto}"
    )
    #print("\nEsperando que la escena quede quieta para capturar...")
    #print("Presiona Q para salir.")

    # --------------------------------------------------------
    # Captura: espera escena quieta -> procesa UNA vez -> espera movimiento
    # --------------------------------------------------------

    ESPERANDO, CONGELADO = "esperando", "congelado"
    estado = ESPERANDO

    gris_prev = None
    quietos = 0
    con_movimiento = 0
    vista_congelada = None

    escenas_procesadas = 0
    
    #Esta lista almacenará los resultados de todas las escenas.
    resumen_final = []


    finalizado_correctamente = False

    try:

        while not detener_evento.is_set():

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
                        poner_estado(frame, "Procesando...", (0, 255, 255))
                    )

                    detecciones, cuadro, resumen_escena = procesar_escena(
                        proc, cap, ancho, alto,
                        catalogo_original, catalogo_referencia
                    )

                    escenas_procesadas += 1
                    


                    for resultado in resumen_escena:
                        resultado["escena"] = escenas_procesadas
                        resumen_final.append(resultado)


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
                        )
                    )

            else:  # CONGELADO

                con_movimiento = con_movimiento + 1 if dif >= UMBRAL_MOVIMIENTO else 0

                if con_movimiento >= FRAMES_MOVIMIENTO:
                    estado = ESPERANDO
                    quietos = 0
                    vista_congelada = None
                    #print("\nMovimiento detectado. Esperando que la escena quede quieta...")
                    mostrar_frame(
                        poner_estado(
                            frame,
                            f"Esperando quietud {quietos}/{FRAMES_ESTABLES}"
                        )
                    )

                else:
                
                    mostrar_frame(
                        poner_estado(vista_congelada, "Resultado (mueve piezas para re-capturar)", (0, 255, 120))
                    )


        finalizado_correctamente = True

    except Exception:
        logger.exception(
            "Error inesperado durante la ejecución del módulo de Identificación."
        )
        raise
    
    finally:

        cap.release()

        print("\n" + "=" * 60)
        print("IDENTIFICACIÓN FINALIZADA")
        print("=" * 60)

        print(f"Escenas procesadas: {escenas_procesadas}")
        print(f"Referencias originales: {len(catalogo_original)}")
        print(f"Muestras guardadas para {REF_ACTUAL}: {len(catalogo_referencia)}")

        if finalizado_correctamente:
            logger.info("Módulo de Identificación finalizado correctamente.")
        else:
            logger.warning("Módulo de Identificación finalizado de forma inesperada.")


        logger.info(f"Referencia procesada: {REF_ACTUAL}")
        logger.info(f"Total de piezas identificadas: {len(resumen_final)}")
    

        # Total acumulado de piezas identificadas
        total_piezas = len(resumen_final)

        if resumen_final:

            print("\n" + "=" * 100)
            print(f"RESUMEN FINAL DE IDENTIFICACION - {REF_ACTUAL}")
            print("=" * 100)

            print(
                f"{'Escena':>7} {'Pieza':>12} {'Sim':>7} "
                f"{'Largo px':>10} {'Ancho px':>10} "
                f"{'Area px':>10} {'Score':>8}  Estado"
            )

            for r in resumen_final:
                print(
                    f"{r['escena']:>7} "
                    f"{r['pieza']:>12} "
                    f"{r['similitud']:>7.2f} "
                    f"{r['largo']:>10.1f} "
                    f"{r['ancho']:>10.1f} "
                    f"{r['area']:>10.0f} "
                    f"{r['score']:>8.2f}  "
                    f"{r['estado']}"
                )

            print("-" * 100)

        print(f"Total de piezas identificadas: {total_piezas}")

        # Enviar el total a la interfaz gráfica
        if mostrar_resultado is not None:
            mostrar_resultado(total_piezas)

