"""
Deteccion, seguimiento y conteo de piezas de cuero sobre banda transportadora.
COPIA DE contar_video.py AJUSTADA A pruebavideo2.mp4.

Lo unico que cambia respecto del original son los parametros de la
CONFIGURACION, porque este video se grabo distinto:
  - Resolucion 1280x720 en vez de 960x540.
  - Trae barras negras: el contenido real va de y=144 a y=564. Por eso el
    recorte del original (y 110-262) caia en la zona negra y salia todo vacio.
  - Las piezas son rectangulares y el prompt "dark flat object" NO las ve
    (0.00 en los cuadros 560 y 620, donde la pieza se distingue perfecto).
    "dark rectangle" las ve con 0.88-0.94.
  - La banda va mucho mas lenta y con paradas.

MOTOR DE DETECCION
------------------
Se usa el modelo de IMAGEN de SAM3 cuadro por cuadro, no el predictor de
video. Medido sobre este video: el predictor de video, aun bajandole sus
umbrales internos de fabrica de 0.5/0.7 a 0.05/0.10, abrio solo 3 objetos
utiles y perdio piezas que se ven perfectamente (cuadro 810: el modelo de
imagen da 0.93 y el de video no devuelve nada). Ademas el modelo de imagen
sobre la banda recortada tarda 0.068 s por cuadro, mas rapido que propagar.

El seguimiento lo hacemos nosotros. Sobre una banda el movimiento es 1-D y
monotono, asi que asociar detecciones entre cuadros por posicion predicha es
mas fiable y mucho mas transparente que el rastreador interno de SAM3.

CONTEO
------
No se cuentan detecciones por cuadro sino tracklets unicos que cruzan una
linea virtual. Es la unica forma correcta de contar flujo sobre una banda.
"""

import os
import json
import shutil
import argparse

import cv2
import numpy as np
import torch
from PIL import Image

from sam3 import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor

# RODEO: la NMS de mascaras de SAM3 usa un kernel Triton que no compila en
# esta maquina (Triton necesita compilar cuda_utils.c y falta Python.h, del
# paquete python3.12-dev). El propio modulo trae una implementacion CPU
# equivalente, asi que la forzamos. Solo corre sobre unas pocas decenas de
# detecciones, el sobrecosto es despreciable.
# Solucion definitiva: sudo apt install python3.12-dev



#------------------------------
## LINUX
##import sam3.perflib.nms as _nms

##_nms.generic_nms = _nms.generic_nms_cpu
#------------------------------





# ============================================================
# CONFIGURACION
# ============================================================

#VIDEO_PATH = "/home/centralviaterrestre/Natalia/PlantaCuero/videos/pruebavideo2.mp4"
VIDEO_PATH = "C:/PlantaCuero/PlantaCuero/videos/pruebavideo2.mp4"

#CHECKPOINT_PATH = "/home/centralviaterrestre/Natalia/PlantaCuero/sam3.pt"
CHECKPOINT_PATH = "C:/PlantaCuero/PlantaCuero/sam3.pt"

#OUTPUT_DIR = "/home/centralviaterrestre/Natalia/PlantaCuero/sam3/resultados_video2"
OUTPUT_DIR = "C:/PlantaCuero/PlantaCuero/sam3/resultados_video2"

# El prompt es el parametro mas sensible y NO se traslada de un video a otro.
# Medido sobre los cuadros 560, 620, 800 y 985 de este video:
#     "dark rectangle"    -> 0.94  0.90  0.91  0.72
#     "dark flat object"  -> 0.00  0.00  0.69  0.36     <- el del video 1
#     "leather piece"     -> 0.00  0.00  0.32  0.22
# Las piezas de este video son rectangulares y el modelo responde a eso.
PROMPT = "dark rectangle"

# Region util: la franja donde se ve la banda.
# OJO: este video tiene barras negras arriba y abajo; el contenido real va de
# y=144 a y=564. La banda (oliva, saturacion alta) esta entre y=244 y y=374.
# Se toma 180-440 para dejarle margen a la pieza por arriba y por abajo: con
# el recorte pegado a la banda (235-390) la pieza del cuadro 800 baja de
# 0.91 a 0.79 porque queda rozando el borde.
BANDA_Y0, BANDA_Y1 = 180, 440
FACTOR_ZOOM = 3

# Umbral de deteccion por cuadro. Bajo a proposito: preferimos detectar de
# mas y filtrar despues por tracklet, que es donde tenemos evidencia temporal.
UMBRAL = 0.30

# Seguimiento
# En este video la banda va lenta y se detiene: el desplazamiento mediano
# medido por correlacion es 0 px/cuadro, y en los tramos en que avanza va
# entre 4 y 20 px/cuadro (en el video 1 eran 23 constantes). Por eso la
# velocidad inicial es baja: el tracker la re-estima sola en cuanto asocia
# dos detecciones, pero si arranca en 23 se le escapan las piezas paradas.
MAX_HUECO = 20          # cuadros que un tracklet sobrevive sin deteccion
VEL_INICIAL = 8.0       # px/cuadro al abrir un tracklet
TOL_POSICION = 160.0    # px de tolerancia alrededor de la posicion predicha

# Un tracklet debe verse al menos esto para considerarse una pieza real
MIN_FRAMES = 4
MIN_AREA_PX = 1500

# Tope de tamano, como fraccion del recorte de banda. Con el prompt
# "dark rectangle" el modelo devuelve tambien LA BANDA ENTERA como objeto
# (es, literalmente, un rectangulo oscuro): mascaras de ~210000 px2, el 63%
# del recorte, con scores de 0.33 a 0.42. Ademas devuelve TROZOS de banda:
# ~95000 px2, el 29% del recorte (cuadros 524-676). La pieza real mas grande
# de este video ocupa 42050 px2, el 13%. Con 0.20 se van los trozos de banda
# y queda un margen del 60% sobre la pieza real mas grande.
MAX_FRACCION_AREA = 0.20

# Sin calibrar no hay milimetros. Es lo primero que hay que fijar en el
# montaje definitivo.
MM_POR_PIXEL = None


# ============================================================
# UTILIDADES
# ============================================================

def leer_metadatos(path):
    cap = cv2.VideoCapture(path)
    meta = {
        "fps": cap.get(cv2.CAP_PROP_FPS),
        "frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "ancho": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "alto": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    }
    cap.release()
    return meta


def medir_mascara(mask):
    """
    Medidas geometricas de una mascara binaria dentro del recorte de banda.
    `cortada` indica que la pieza toca un borde del recorte: en ese caso la
    medida NO sirve para identificar contra un catalogo, solo para seguirla.
    """

    ys, xs = np.nonzero(mask)

    if len(xs) == 0:
        return None

    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())

    alto_img, ancho_img = mask.shape

    cortada = (
        x0 <= 1 or x1 >= ancho_img - 2 or y0 <= 1 or y1 >= alto_img - 2
    )

    m = mask.astype(np.uint8) * 255

    # Limpieza: quitar motas sueltas y tapar huecos pequenos
    k = np.ones((5, 5), np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)

    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

    if not contours:
        return None

    contour = max(contours, key=cv2.contourArea)

    area = float(cv2.contourArea(contour))
    perimetro = float(cv2.arcLength(contour, True))

    (_, _), (w, h), _ = cv2.minAreaRect(contour)
    largo, ancho = float(max(w, h)), float(min(w, h))

    return {
        "area": area,
        "perimetro": perimetro,
        "largo": largo,
        "ancho": ancho,
        "elongacion": largo / max(ancho, 1e-6),
        "extent": area / max(largo * ancho, 1e-6),
        "bbox": [x0, y0, x1, y1],
        "centroide": [float(xs.mean()), float(ys.mean())],
        "cortada": bool(cortada),
        "npix": int(len(xs)),
    }


def detectar(proc, roi, prompt, umbral):
    """Corre el modelo de imagen sobre un recorte y devuelve [(mascara, score)]."""

    pil = Image.fromarray(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB))

    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        st = proc.set_image(pil)
        st = proc.set_text_prompt(state=st, prompt=prompt)

    masks = st["masks"].float().cpu().numpy()
    scores = st["scores"].float().cpu().numpy().ravel()

    cand = [(float(scores[i]), masks[i, 0] > 0.5)
            for i in range(len(scores)) if scores[i] >= umbral]
    cand.sort(key=lambda c: -c[0])

    # NMS por mascara. SAM3 devuelve varias mascaras casi identicas de la
    # misma pieza; si no se suprimen, cada duplicado abre su propio tracklet
    # y el seguimiento salta entre ellos (se vio con la pieza del cuadro 232,
    # que alternaba entre dos ids). Se suprime tanto por IoU como por
    # contencion, para matar tambien las mascaras que son un trozo de otra.
    salida = []
    for score, m in cand:
        duplicada = False
        for _s_prev, m_prev in salida:
            inter = np.logical_and(m, m_prev).sum()
            if inter == 0:
                continue
            union = np.logical_or(m, m_prev).sum()
            if inter / union > 0.4 or inter / max(m.sum(), 1) > 0.7:
                duplicada = True
                break
        if not duplicada:
            salida.append((score, m))

    return [(m, s) for s, m in salida]


# ============================================================
# SEGUIMIENTO
# ============================================================

class Tracklet:
    """Una pieza siguiendo su camino por la banda."""

    _siguiente_id = 0

    def __init__(self, med, score, mask, frame):
        Tracklet._siguiente_id += 1
        self.id = Tracklet._siguiente_id
        self.serie = []
        self.vel = VEL_INICIAL
        self.ultimo_frame = frame
        self.mejor = None
        self.mejor_mask = None
        self.mejor_score = 0.0
        self.actualizar(med, score, mask, frame)

    def predecir(self, frame):
        dt = frame - self.ultimo_frame
        return self.serie[-1]["centroide"][0] + self.vel * dt

    def actualizar(self, med, score, mask, frame):
        if self.serie:
            dt = max(frame - self.ultimo_frame, 1)
            v = (med["centroide"][0] - self.serie[-1]["centroide"][0]) / dt
            # media movil: la velocidad de banda es constante, suavizar evita
            # que una mascara mal segmentada descarrile el tracklet
            self.vel = 0.7 * self.vel + 0.3 * v

        med = dict(med)
        med["frame"] = frame
        med["score"] = score
        self.serie.append(med)
        self.ultimo_frame = frame

        # La medida buena es la de la vista completa mas grande: una pieza
        # cortada por el borde siempre mide de menos.
        if not med["cortada"] and med["area"] > (
            self.mejor["area"] if self.mejor else 0
        ):
            self.mejor = med
            self.mejor_mask = mask.copy()
            self.mejor_score = score


def fusionar_tracklets(tracklets):
    """
    Une tracklets que son la misma pieza vista dos veces. Pasa cuando el
    detector pierde la pieza unos cuadros y al recuperarla abre un tracklet
    nuevo, o cuando dos mascaras de la misma pieza sobreviven a la NMS.
    Criterio: coinciden en el tiempo y sus centros estan mas cerca que media
    pieza, o uno arranca justo donde el otro se quedo, a la velocidad de banda.
    """

    tracklets = sorted(tracklets, key=lambda t: t.serie[0]["frame"])
    fusionados = []

    for t in tracklets:
        destino = None

        for u in fusionados:
            largo_ref = max(
                np.median([x["largo"] for x in t.serie]),
                np.median([x["largo"] for x in u.serie]),
            )

            # a) se solapan en el tiempo y van pegados
            comunes = set(x["frame"] for x in t.serie) & set(
                x["frame"] for x in u.serie
            )
            if comunes:
                xt = {x["frame"]: x["centroide"][0] for x in t.serie}
                xu = {x["frame"]: x["centroide"][0] for x in u.serie}
                d = np.median([abs(xt[f] - xu[f]) for f in comunes])
                if d < 0.6 * largo_ref:
                    destino = u
                    break
                continue

            # b) uno continua al otro: la pieza estaria donde predice la banda
            if t.serie[0]["frame"] > u.ultimo_frame:
                dt = t.serie[0]["frame"] - u.ultimo_frame
                if dt <= MAX_HUECO:
                    xp = u.serie[-1]["centroide"][0] + u.vel * dt
                    if abs(t.serie[0]["centroide"][0] - xp) < 0.6 * largo_ref:
                        destino = u
                        break

        if destino is None:
            fusionados.append(t)
            continue

        for med in t.serie:
            destino.serie.append(med)
            if not med["cortada"] and med["area"] > (
                destino.mejor["area"] if destino.mejor else 0
            ):
                destino.mejor = med
        destino.serie.sort(key=lambda x: x["frame"])
        destino.ultimo_frame = max(destino.ultimo_frame, t.ultimo_frame)
        if t.mejor is not None and t.mejor is destino.mejor:
            destino.mejor_mask = t.mejor_mask
            destino.mejor_score = t.mejor_score

    return fusionados


def asociar(activos, detecciones, frame):
    """
    Asigna cada deteccion al tracklet cuya posicion predicha este mas cerca.
    Greedy sobre el costo, con puerta de distancia: sobre una banda el orden
    en x es estable, no hace falta Hungarian.
    Devuelve {indice_deteccion: indice_tracklet}.
    """

    pares = []
    for i, t in enumerate(activos):
        xp = t.predecir(frame)
        for j, (med, _score, _m) in enumerate(detecciones):
            d = abs(med["centroide"][0] - xp)
            if d <= TOL_POSICION:
                pares.append((d, i, j))

    pares.sort()

    usados_t, usados_d, asignacion = set(), set(), {}
    for _d, i, j in pares:
        if i in usados_t or j in usados_d:
            continue
        usados_t.add(i)
        usados_d.add(j)
        asignacion[j] = i

    return asignacion


# ============================================================
# PROGRAMA
# ============================================================

def main():

    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default=VIDEO_PATH)
    ap.add_argument("--prompt", default=PROMPT)
    ap.add_argument("--salida", default=OUTPUT_DIR)
    ap.add_argument("--umbral", type=float, default=UMBRAL)
    ap.add_argument("--zoom", type=int, default=FACTOR_ZOOM)
    ap.add_argument("--paso", type=int, default=1,
                    help="procesar 1 de cada N cuadros")
    args = ap.parse_args()

    meta = leer_metadatos(args.video)

    print("=" * 70)
    print("CONTEO DE PIEZAS EN VIDEO")
    print("=" * 70)
    print(f"\nVideo    : {args.video}")
    print(f"Formato  : {meta['ancho']}x{meta['alto']}  "
          f"{meta['fps']:.1f} fps  {meta['frames']} cuadros  "
          f"{meta['frames']/meta['fps']:.1f} s")
    print(f"Prompt   : '{args.prompt}'   umbral={args.umbral}")
    print(f"Banda    : y de {BANDA_Y0} a {BANDA_Y1} "
          f"({BANDA_Y1-BANDA_Y0} px de {meta['alto']}), ampliada x{args.zoom}")

    if os.path.exists(args.salida):
        shutil.rmtree(args.salida)
    os.makedirs(args.salida)

    print("\nCargando modelo de imagen...")

    #modelo = build_sam3_image_model(checkpoint_path=CHECKPOINT_PATH)

    #usa el checkpoint local sam3.pt, en vez de intentar recurrir a Hugging Face.
    modelo = build_sam3_image_model(
    checkpoint_path=CHECKPOINT_PATH,
    load_from_HF=False
    )


    proc = Sam3Processor(modelo, confidence_threshold=args.umbral)

    z = args.zoom
    ancho_roi = meta["ancho"]
    alto_roi = BANDA_Y1 - BANDA_Y0

    cap = cv2.VideoCapture(args.video)

    ruta_anotado = os.path.join(args.salida, "anotado.mp4")
    escritor = cv2.VideoWriter(
        ruta_anotado, cv2.VideoWriter_fourcc(*"mp4v"),
        meta["fps"] / args.paso, (ancho_roi, alto_roi),
    )
    colores = [(0, 255, 0), (0, 128, 255), (255, 0, 255), (0, 255, 255),
               (255, 128, 0), (128, 0, 255), (0, 0, 255), (255, 255, 0)]

    activos, terminados = [], []
    n_det_total = 0

    print("\nProcesando cuadros...")

    f_idx = -1
    while True:
        ok, cuadro = cap.read()
        if not ok:
            break
        f_idx += 1
        if f_idx % args.paso:
            continue

        recorte = cuadro[BANDA_Y0:BANDA_Y1]
        grande = cv2.resize(recorte, (ancho_roi * z, alto_roi * z),
                            interpolation=cv2.INTER_CUBIC)

        detecciones = []
        for m, score in detectar(proc, grande, args.prompt, args.umbral):
            med = medir_mascara(m)
            if med is None or med["area"] / (z * z) < 300:
                continue
            # todo a pixeles del video original
            for c in ("largo", "ancho", "perimetro"):
                med[c] /= z
            med["area"] /= z * z
            med["bbox"] = [v / z for v in med["bbox"]]
            med["centroide"] = [v / z for v in med["centroide"]]

            # descartar la banda: una pieza no puede ocupar medio carril
            if med["area"] > MAX_FRACCION_AREA * ancho_roi * alto_roi:
                continue

            detecciones.append((med, score, m))

        n_det_total += len(detecciones)

        # cerrar tracklets que llevan mucho sin verse
        vivos = []
        for t in activos:
            if f_idx - t.ultimo_frame > MAX_HUECO:
                terminados.append(t)
            else:
                vivos.append(t)
        activos = vivos

        asignacion = asociar(activos, detecciones, f_idx)

        # primero las asignadas, para que los tracklets nuevos no desordenen
        # los indices de `activos` que usa la asignacion
        for j, (med, score, m) in enumerate(detecciones):
            if j in asignacion:
                activos[asignacion[j]].actualizar(med, score, m, f_idx)

        de_quien = {}
        for j, (med, score, m) in enumerate(detecciones):
            if j in asignacion:
                de_quien[j] = activos[asignacion[j]]
            else:
                nuevo = Tracklet(med, score, m, f_idx)
                activos.append(nuevo)
                de_quien[j] = nuevo

        # cuadro anotado
        vista = recorte.copy()
        for j, (med, score, m) in enumerate(detecciones):
            t = de_quien[j]
            color = colores[t.id % len(colores)]
            chico = cv2.resize(m.astype(np.uint8), (ancho_roi, alto_roi),
                               interpolation=cv2.INTER_NEAREST)
            cont, _ = cv2.findContours(chico, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(vista, cont, -1, color, 2)
            cx, cy = med["centroide"]
            cv2.putText(vista, f"{t.id} ({score:.2f})", (int(cx) - 30, int(cy)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        cv2.putText(vista, str(f_idx), (5, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        escritor.write(vista)

        if f_idx % 100 == 0:
            print(f"  cuadro {f_idx}/{meta['frames']}  "
                  f"abiertos: {len(activos)}  cerrados: {len(terminados)}")

    cap.release()
    escritor.release()

    terminados.extend(activos)
    antes = len(terminados)
    terminados = fusionar_tracklets(terminados)
    print(f"\nDetecciones acumuladas : {n_det_total}")
    print(f"Tracklets              : {antes} -> {len(terminados)} tras fusionar")
    print(f"Video anotado          : {ruta_anotado}")

    # ============================================================
    # FILTRADO
    # ============================================================

    print("\n" + "=" * 70)
    print("TRACKLETS")
    print("=" * 70)

    validos, descartados = [], []

    for t in sorted(terminados, key=lambda t: t.serie[0]["frame"]):

        s = t.serie
        area_max = max(x["area"] for x in s)

        info = {
            "id": t.id,
            "frames": len(s),
            "frame_ini": s[0]["frame"],
            "frame_fin": s[-1]["frame"],
            "area_max_px": area_max,
            "x_ini": s[0]["centroide"][0],
            "x_fin": s[-1]["centroide"][0],
            "vel_px_frame": t.vel,
            "score_max": max(x["score"] for x in s),
            "vistas_completas": sum(1 for x in s if not x["cortada"]),
            "medida": t.mejor,
        }

        if len(s) < MIN_FRAMES or area_max < MIN_AREA_PX:
            info["motivo"] = f"ruido (cuadros={len(s)}, area={area_max:.0f})"
            descartados.append(info)
        else:
            validos.append(info)

    print(f"\n{'id':>4} {'cuadros':>8} {'rango':>13} {'area_max':>9} "
          f"{'x_ini':>7} {'x_fin':>7} {'vel':>6} {'score':>6} {'compl':>6}")

    for v in validos:
        print(f"{v['id']:>4} {v['frames']:>8} "
              f"{v['frame_ini']:>5}-{v['frame_fin']:<7} "
              f"{v['area_max_px']:>9.0f} {v['x_ini']:>7.0f} {v['x_fin']:>7.0f} "
              f"{v['vel_px_frame']:>6.1f} {v['score_max']:>6.2f} "
              f"{v['vistas_completas']:>6}")

    if descartados:
        print(f"\nDescartados por ruido: {len(descartados)}")
        for d in descartados[:15]:
            print(f"  id {d['id']}: {d['motivo']}")

    # ============================================================
    # CONTEO
    # ============================================================

    linea_x = ancho_roi / 2
    cruzaron = [v for v in validos
                if min(v["x_ini"], v["x_fin"]) < linea_x < max(v["x_ini"], v["x_fin"])]

    sentido = "sin datos"
    if validos:
        avance = float(np.median([v["x_fin"] - v["x_ini"] for v in validos]))
        sentido = "izquierda->derecha" if avance > 0 else "derecha->izquierda"

    print("\n" + "=" * 70)
    print("CONTEO")
    print("=" * 70)
    print(f"\nSentido de la banda      : {sentido}")
    print(f"Linea de conteo en x     : {linea_x:.0f}")
    print(f"\nTracklets validos        : {len(validos)}")
    print(f"Cruzaron la linea        : {len(cruzaron)}   <-- CONTEO")

    medibles = [v for v in validos if v["medida"] is not None]
    print(f"Medibles (vista completa): {len(medibles)} de {len(validos)}")

    if medibles:
        print(f"\n{'id':>4} {'largo_px':>9} {'ancho_px':>9} {'area_px':>9} "
              f"{'elong':>6} {'cuadro':>7}")
        for v in medibles:
            m = v["medida"]
            print(f"{v['id']:>4} {m['largo']:>9.1f} {m['ancho']:>9.1f} "
                  f"{m['area']:>9.0f} {m['elongacion']:>6.2f} {m['frame']:>7}")

    if MM_POR_PIXEL is None:
        print("\nAVISO: MM_POR_PIXEL sin calibrar, las medidas van en pixeles.")
        print("       Sin calibrar no se pueden comparar contra un catalogo.")

    # ============================================================
    # SALIDAS
    # ============================================================

    por_id = {t.id: t for t in terminados}
    for v in validos:
        t = por_id[v["id"]]
        if t.mejor_mask is not None:
            cv2.imwrite(
                os.path.join(args.salida, f"pieza_id{v['id']:03d}_mascara.png"),
                t.mejor_mask.astype(np.uint8) * 255,
            )

    with open(os.path.join(args.salida, "conteo.json"), "w") as f:
        json.dump({
            "video": args.video, "prompt": args.prompt, "umbral": args.umbral,
            "zoom": args.zoom, "paso": args.paso, "metadatos": meta,
            "sentido": sentido, "conteo": len(cruzaron),
            "tracklets_validos": len(validos), "medibles": len(medibles),
            "mm_por_pixel": MM_POR_PIXEL, "detalle": validos,
        }, f, indent=2, default=float)

    print(f"\nResultados en: {args.salida}")


if __name__ == "__main__":
    main()
