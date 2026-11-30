"""
Reconocimiento e identificacion de piezas de cuero por referencia.

A diferencia de contar_video.py, aqui las piezas NO se mueven: estan puestas
sobre una mesa clara. Eso permite hacer las dos cosas que faltaban:

  1. ASIGNAR ID DE REFERENCIA. Cada pieza se compara contra un catalogo:
     si coincide con una referencia conocida recibe SU id; si no, se crea una
     referencia nueva. El catalogo se guarda y se reusa en la siguiente corrida,
     asi que los ids son estables entre videos.

  2. MEDIR LA REPETIBILIDAD. Como la pieza esta quieta, se puede medir la
     MISMA pieza en varios cuadros y ver cuanto varia la medida. Ese numero es
     el que decide si un umbral de reconocimiento es posible: si la misma pieza
     varia mas de lo que se diferencian dos referencias, no hay umbral que
     sirva. Hasta ahora lo estabamos suponiendo.

El conteo por referencia sale solo: es el tamano de cada grupo.

DESCRIPTOR
----------
IoU alineado a escala fisica (el mismo de auditar_separabilidad.py): se rota
cada pieza para que su eje principal quede horizontal y se superponen SIN
normalizar el tamano, probando las 4 variantes por si la pieza esta volteada.
Todas las piezas de un mismo video comparten camara, asi que comparten mm/px
y son directamente comparables en pixeles.
"""

import os
import json
import shutil
import argparse
import itertools

import cv2
import numpy as np
import torch
from PIL import Image

from sam3 import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor

from auditar_separabilidad import forma_canonica, iou_fisico

# RODEO: la NMS de mascaras de SAM3 usa un kernel Triton que no compila en esta
# maquina (falta Python.h, del paquete python3.12-dev). El modulo trae una
# implementacion CPU equivalente. Definitivo: sudo apt install python3.12-dev


#------------------------------
## LINUX
#import sam3.perflib.nms as _nms

#_nms.generic_nms = _nms.generic_nms_cpu
#------------------------------




# ============================================================
# CONFIGURACION
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

VIDEO_PATH = os.path.join(BASE_DIR, "videos", "pruebavideo3.mp4")
CHECKPOINT_PATH = os.path.join(BASE_DIR, "sam3.pt")
OUTPUT_DIR = os.path.join(BASE_DIR, "resultados_referencias")
CATALOGO_DIR = os.path.join(BASE_DIR, "catalogo")

#Rutas viejas 
#VIDEO_PATH = "/home/centralviaterrestre/Natalia/PlantaCuero/videos/pruebavideo3.mp4"
#CHECKPOINT_PATH = "/home/centralviaterrestre/Natalia/PlantaCuero/sam3.pt"
#OUTPUT_DIR = "/home/centralviaterrestre/Natalia/PlantaCuero/sam3/resultados_referencias"
#CATALOGO_DIR = "/home/centralviaterrestre/Natalia/PlantaCuero/sam3/catalogo"

# Medido sobre los cuadros 1196, 2392 y 2960 de este video: con este prompt
# las piezas reales quedan entre 0.71 y 0.85 y el ruido cae a 0.27. Es la
# separacion mas limpia de los 7 prompts probados.
PROMPT = "dark flat object"
UMBRAL = 0.45

FACTOR_ZOOM = 2

# Cuadros a promediar dentro de la ventana quieta. Mas cuadros dan mejor
# estimacion de la repetibilidad; el costo es lineal (~0.07 s por cuadro).
N_MUESTRAS = 12

# Dos detecciones en cuadros distintos son la MISMA pieza fisica si se
# superponen en la imagen. Como la pieza esta quieta, el solape es altisimo.
IOU_MISMA_PIEZA = 0.60

# Dos piezas son la MISMA REFERENCIA si su forma a escala fisica se parece
# mas que esto. NO es un numero inventado: barriendo el umbral sobre este video
# hay una MESETA de 0.82 a 0.94 donde la respuesta no cambia (6 referencias,
# agrupando 1-2 y 7-8). Por debajo de 0.82 se traga el trapecio dentro del
# grupo equivocado; por encima de 0.94 separa dos piezas que si son iguales.
# 0.88 es el centro de esa meseta.
# Ojo: sobre las piezas rectangulares de los videos de banda el margen util era
# NEGATIVO (ver auditar_separabilidad.py). Este umbral vale para siluetas
# distintivas bien iluminadas, no en general.
UMBRAL_REFERENCIA = 0.88

MIN_AREA_PX = 400


# ============================================================
# VENTANAS QUIETAS
# ============================================================

def ventanas_quietas(video, umbral_mov=1.2, minimo=60):
    """
    Devuelve los tramos donde nada se mueve, como (inicio, fin, largo).
    Medir la misma pieza exige que este quieta; si alguien esta acomodando
    piezas, las medidas de ese tramo no sirven.
    """

    cap = cv2.VideoCapture(video)
    prev, dif = None, []

    while True:
        ok, im = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(cv2.resize(im, (184, 120)), cv2.COLOR_BGR2GRAY).astype(np.float32)
        dif.append(0.0 if prev is None else float(np.abs(g - prev).mean()))
        prev = g

    cap.release()

    quieto = np.array(dif) < umbral_mov
    ventanas, i = [], 0

    while i < len(quieto):
        if quieto[i]:
            j = i
            while j < len(quieto) and quieto[j]:
                j += 1
            if j - i >= minimo:
                ventanas.append((i, j - 1, j - i))
            i = j
        else:
            i += 1

    return ventanas


# ============================================================
# DETECCION
# ============================================================

def detectar(proc, img, prompt, umbral):
    """Corre el modelo de imagen y devuelve [(mascara, score)] tras NMS."""

    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        st = proc.set_image(pil)
        st = proc.set_text_prompt(state=st, prompt=prompt)

    masks = st["masks"].float().cpu().numpy()
    scores = st["scores"].float().cpu().numpy().ravel()

    cand = [(float(scores[i]), masks[i, 0] > 0.5)
            for i in range(len(scores)) if scores[i] >= umbral]
    cand.sort(key=lambda c: -c[0])

    # NMS: SAM3 devuelve varias mascaras casi identicas de la misma pieza
    salida = []
    for score, m in cand:
        dup = False
        for _s, m_prev in salida:
            inter = np.logical_and(m, m_prev).sum()
            if inter == 0:
                continue
            if (inter / np.logical_or(m, m_prev).sum() > 0.4
                    or inter / max(m.sum(), 1) > 0.7):
                dup = True
                break
        if not dup:
            salida.append((score, m))

    return [(m, s) for s, m in salida]


def medir(mask):
    """Medidas geometricas de una mascara binaria."""

    m = mask.astype(np.uint8) * 255
    k = np.ones((5, 5), np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)

    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None

    contour = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(contour))
    if area <= 0:
        return None

    (_, _), (w, h), _ = cv2.minAreaRect(contour)
    largo, ancho = float(max(w, h)), float(min(w, h))

    ys, xs = np.nonzero(mask)
    alto_img, ancho_img = mask.shape

    return {
        "area": area,
        "perimetro": float(cv2.arcLength(contour, True)),
        "largo": largo,
        "ancho": ancho,
        "elongacion": largo / max(ancho, 1e-6),
        "extent": area / max(largo * ancho, 1e-6),
        "centroide": [float(xs.mean()), float(ys.mean())],
        "cortada": bool(xs.min() <= 1 or xs.max() >= ancho_img - 2
                        or ys.min() <= 1 or ys.max() >= alto_img - 2),
    }


# ============================================================
# CATALOGO
# ============================================================

def cargar_catalogo(directorio):
    """Lee el catalogo persistente. Devuelve lista de referencias."""

    ruta = os.path.join(directorio, "catalogo.json")
    if not os.path.exists(ruta):
        return []

    refs = json.load(open(ruta))["referencias"]

    for r in refs:
        m = cv2.imread(os.path.join(directorio, r["mascara"]), cv2.IMREAD_GRAYSCALE)
        r["forma"] = forma_canonica(m) if m is not None else None

    return [r for r in refs if r["forma"] is not None]


def guardar_catalogo(directorio, refs):
    os.makedirs(directorio, exist_ok=True)

    salida = []
    for r in refs:
        nombre = f"{r['ref']}.png"
        cv2.imwrite(os.path.join(directorio, nombre), r["forma"])
        salida.append({
            "ref": r["ref"], "mascara": nombre,
            "largo": r["largo"], "ancho": r["ancho"], "area": r["area"],
            "vistas": r.get("vistas", 1),
        })

    with open(os.path.join(directorio, "catalogo.json"), "w") as f:
        json.dump({"referencias": salida}, f, indent=2, default=float)


# ============================================================
# PROGRAMA
# ============================================================

def main():

    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default=VIDEO_PATH)
    ap.add_argument("--prompt", default=PROMPT)
    ap.add_argument("--umbral", type=float, default=UMBRAL)
    ap.add_argument("--salida", default=OUTPUT_DIR)
    ap.add_argument("--catalogo", default=CATALOGO_DIR)
    ap.add_argument("--umbral-ref", type=float, default=UMBRAL_REFERENCIA)
    ap.add_argument("--muestras", type=int, default=N_MUESTRAS)
    ap.add_argument("--reiniciar-catalogo", action="store_true",
                    help="empezar el catalogo desde cero")
    args = ap.parse_args()

    print("=" * 74)
    print("RECONOCIMIENTO DE PIEZAS POR REFERENCIA")
    print("=" * 74)

    cap = cv2.VideoCapture(args.video)
    meta = {
        "fps": cap.get(cv2.CAP_PROP_FPS),
        "frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "ancho": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "alto": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    }
    cap.release()

    print(f"\nVideo  : {args.video}")
    print(f"Formato: {meta['ancho']}x{meta['alto']}  {meta['fps']:.1f} fps  "
          f"{meta['frames']} cuadros")
    print(f"Prompt : '{args.prompt}'   umbral deteccion={args.umbral}")

    if os.path.exists(args.salida):
        shutil.rmtree(args.salida)
    os.makedirs(args.salida)

    # ------------------------------------------------------------
    # ventana quieta con todas las piezas: la ultima
    # ------------------------------------------------------------

    print("\nBuscando tramos sin movimiento...")
    ventanas = ventanas_quietas(args.video)

    if not ventanas:
        print("No hay ningun tramo quieto. Este script necesita piezas paradas.")
        return

    for a, b, n in ventanas:
        print(f"   {a:5d}-{b:<5d} ({n} cuadros, {n/meta['fps']:.1f} s)")

    ini, fin, _ = ventanas[-1] #Usamos solo el ultimo tramo
    muestras = np.linspace(ini, fin, args.muestras).astype(int)
    print(f"\nSe usa el ultimo tramo: {ini}-{fin}, {len(muestras)} cuadros muestreados")

    # ------------------------------------------------------------
    # deteccion
    # ------------------------------------------------------------

    print("\nCargando modelo...")
    modelo = build_sam3_image_model(checkpoint_path=CHECKPOINT_PATH)
    proc = Sam3Processor(modelo, confidence_threshold=args.umbral)

    z = FACTOR_ZOOM
    cap = cv2.VideoCapture(args.video)

    objetos = []          # piezas fisicas, cada una con varias observaciones
    ultimo_cuadro = None

    print("Detectando...")

    for f in muestras:

        cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
        ok, cuadro = cap.read()
        if not ok:
            continue
        ultimo_cuadro = cuadro

        grande = cv2.resize(cuadro, None, fx=z, fy=z, interpolation=cv2.INTER_CUBIC)

        for m, score in detectar(proc, grande, args.prompt, args.umbral):

            chico = cv2.resize(m.astype(np.uint8), (meta["ancho"], meta["alto"]),
                               interpolation=cv2.INTER_NEAREST) > 0
            med = medir(chico)

            if med is None or med["area"] < MIN_AREA_PX:
                continue

            # ¿ya vimos esta pieza? esta quieta, asi que se superpone consigo misma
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

    cap.release()

    # solo piezas vistas en la mayoria de los cuadros: lo demas es ruido
    minimo_vistas = max(2, len(muestras) // 2)
    objetos = [o for o in objetos if len(o["obs"]) >= minimo_vistas]

    print(f"\nPiezas fisicas detectadas: {len(objetos)} "
          f"(vistas en >= {minimo_vistas} de {len(muestras)} cuadros)")

    if not objetos:
        return

    # ------------------------------------------------------------
    # repetibilidad: cuanto varia la MISMA pieza entre cuadros
    # ------------------------------------------------------------

    print("\n" + "=" * 74)
    print("REPETIBILIDAD DE LA MEDIDA")
    print("=" * 74)
    print("\nLa misma pieza quieta, medida en varios cuadros. La dispersion de")
    print("aqui es el piso de error: dos referencias que se diferencien menos")
    print("que esto NO se pueden separar.")
    print(f"\n{'pieza':>6} {'vistas':>7} {'largo px':>16} {'ancho px':>16} "
          f"{'area px':>18} {'score':>6}")

    for i, o in enumerate(objetos):
        L = np.array([x["largo"] for x in o["obs"]])
        A = np.array([x["ancho"] for x in o["obs"]])
        S = np.array([x["area"] for x in o["obs"]])
        o["largo"], o["ancho"], o["area"] = float(L.mean()), float(A.mean()), float(S.mean())
        o["cv_largo"] = float(L.std() / max(L.mean(), 1e-6))
        o["cv_ancho"] = float(A.std() / max(A.mean(), 1e-6))
        o["cv_area"] = float(S.std() / max(S.mean(), 1e-6))
        print(f"{i+1:>6} {len(o['obs']):>7} "
              f"{L.mean():>8.1f} +-{L.std():<5.1f} "
              f"{A.mean():>8.1f} +-{A.std():<5.1f} "
              f"{S.mean():>10.0f} +-{S.std():<6.0f} "
              f"{np.mean(o['scores']):>6.2f}")

    cvs = np.array([o["cv_largo"] for o in objetos] + [o["cv_ancho"] for o in objetos])
    print(f"\nVariacion tipica de la medida (coef. de variacion): "
          f"mediana {np.median(cvs)*100:.1f}%, peor {cvs.max()*100:.1f}%")

    # ------------------------------------------------------------
    # agrupacion por referencia
    # ------------------------------------------------------------

    for o in objetos:
        o["forma"] = forma_canonica(o["mejor_mask"].astype(np.uint8) * 255)

    objetos = [o for o in objetos if o["forma"] is not None]
    n = len(objetos)

    S = np.eye(n)
    for i, j in itertools.combinations(range(n), 2):
        S[i, j] = S[j, i] = iou_fisico(objetos[i]["forma"], objetos[j]["forma"])

    print("\n" + "=" * 74)
    print("SIMILITUD ENTRE PIEZAS")
    print("=" * 74)
    print(f"\n{'':>6}" + "".join(f"{i+1:>7}" for i in range(n)))
    for i in range(n):
        fila = "".join(f"{S[i, j]:>7.2f}" if i != j else f"{'-':>7}" for j in range(n))
        print(f"{i+1:>6}{fila}")

    # agrupacion por enlace simple sobre el umbral
    grupo = list(range(n))

    def raiz(a):
        while grupo[a] != a:
            grupo[a] = grupo[grupo[a]]
            a = grupo[a]
        return a

    for i, j in itertools.combinations(range(n), 2):
        if S[i, j] >= args.umbral_ref:
            ri, rj = raiz(i), raiz(j)
            if ri != rj:
                grupo[max(ri, rj)] = min(ri, rj)

    grupos = {}
    for i in range(n):
        grupos.setdefault(raiz(i), []).append(i)

    # ------------------------------------------------------------
    # asignar ID de referencia contra el catalogo persistente
    # ------------------------------------------------------------

    if args.reiniciar_catalogo and os.path.exists(args.catalogo):
        shutil.rmtree(args.catalogo)

    catalogo = cargar_catalogo(args.catalogo)
    print(f"\nCatalogo cargado: {len(catalogo)} referencias conocidas")

    conteo = {}

    for miembros in sorted(grupos.values(), key=lambda g: -len(g)):

        # representante del grupo: la pieza con mejor score
        rep = max(miembros, key=lambda i: objetos[i]["mejor_score"])
        forma = objetos[rep]["forma"]

        # ¿coincide con alguna referencia ya conocida?
        mejor_ref, mejor_sim = None, 0.0
        for r in catalogo:
            s = iou_fisico(forma, r["forma"])
            if s > mejor_sim:
                mejor_ref, mejor_sim = r, s

        if mejor_ref is not None and mejor_sim >= args.umbral_ref:
            ref_id = mejor_ref["ref"]
            mejor_ref["vistas"] = mejor_ref.get("vistas", 1) + len(miembros)
            nuevo = False
        else:
            ref_id = f"REF-{len(catalogo)+1:03d}"
            catalogo.append({
                "ref": ref_id, "forma": forma,
                "largo": objetos[rep]["largo"], "ancho": objetos[rep]["ancho"],
                "area": objetos[rep]["area"], "vistas": len(miembros),
            })
            nuevo = True

        for i in miembros:
            objetos[i]["ref"] = ref_id
        conteo[ref_id] = conteo.get(ref_id, 0) + len(miembros)

        estado = "NUEVA" if nuevo else f"conocida (sim {mejor_sim:.2f})"
        print(f"   {ref_id}  {len(miembros)} pieza(s)  piezas {[i+1 for i in miembros]}  {estado}")

    guardar_catalogo(args.catalogo, catalogo)

    # ------------------------------------------------------------
    # conteo por referencia
    # ------------------------------------------------------------

    print("\n" + "=" * 74)
    print("CONTEO POR REFERENCIA")
    print("=" * 74)
    print(f"\n{'referencia':>12} {'cantidad':>9} {'largo px':>10} {'ancho px':>10} {'area px':>10}")

    for ref, cant in sorted(conteo.items()):
        ms = [o for o in objetos if o.get("ref") == ref]
        print(f"{ref:>12} {cant:>9} "
              f"{np.mean([o['largo'] for o in ms]):>10.1f} "
              f"{np.mean([o['ancho'] for o in ms]):>10.1f} "
              f"{np.mean([o['area'] for o in ms]):>10.0f}")

    print(f"\nTOTAL: {len(objetos)} piezas, {len(conteo)} referencias distintas")

    # margen: lo mas parecido que hay entre dos referencias distintas
    peor = 0.0
    for i, j in itertools.combinations(range(n), 2):
        if objetos[i].get("ref") != objetos[j].get("ref"):
            peor = max(peor, S[i, j])
    dentro = [S[i, j] for i, j in itertools.combinations(range(n), 2)
              if objetos[i].get("ref") == objetos[j].get("ref")]

    print(f"\nUmbral de referencia usado        : {args.umbral_ref:.2f}")
    print(f"Par mas parecido de DISTINTA ref  : {peor:.3f}")
    if dentro:
        print(f"Par menos parecido de la MISMA ref: {min(dentro):.3f}")
        print(f"Ventana util                      : {min(dentro) - peor:+.3f}")
    else:
        print("No hay ninguna referencia repetida en este video.")

    # ------------------------------------------------------------
    # salidas
    # ------------------------------------------------------------

    colores = {}
    paleta = [(0, 200, 255), (0, 255, 120), (255, 120, 0), (255, 0, 200),
              (120, 120, 255), (0, 255, 255), (200, 0, 255), (0, 128, 255)]

    vista = ultimo_cuadro.copy()
    for i, o in enumerate(objetos):
        ref = o.get("ref", "?")
        colores.setdefault(ref, paleta[len(colores) % len(paleta)])
        c = colores[ref]
        cont, _ = cv2.findContours(o["mejor_mask"].astype(np.uint8),
                                   cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vista, cont, -1, c, 2)
        cx, cy = o["obs"][0]["centroide"]
        cv2.putText(vista, ref, (int(cx) - 42, int(cy)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, c, 2)
        cv2.putText(vista, f"#{i+1}", (int(cx) - 14, int(cy) + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, c, 1)

    cv2.imwrite(os.path.join(args.salida, "referencias.png"), vista)

    for i, o in enumerate(objetos):
        cv2.imwrite(os.path.join(args.salida,
                                 f"pieza_{i+1:02d}_{o.get('ref','sin')}.png"),
                    o["mejor_mask"].astype(np.uint8) * 255)

    with open(os.path.join(args.salida, "referencias.json"), "w") as f:
        json.dump({
            "video": args.video, "prompt": args.prompt,
            "umbral_deteccion": args.umbral, "umbral_referencia": args.umbral_ref,
            "tramo": [int(ini), int(fin)], "muestras": len(muestras),
            "conteo_por_referencia": conteo,
            "total_piezas": len(objetos), "total_referencias": len(conteo),
            "par_mas_parecido_distinta_ref": peor,
            "piezas": [{
                "n": i + 1, "ref": o.get("ref"),
                "largo": o["largo"], "ancho": o["ancho"], "area": o["area"],
                "cv_largo": o["cv_largo"], "cv_ancho": o["cv_ancho"],
                "vistas": len(o["obs"]), "score": float(np.mean(o["scores"])),
            } for i, o in enumerate(objetos)],
            "matriz": S.tolist(),
        }, f, indent=2, default=float)

    print(f"\nResultados en: {args.salida}")
    print(f"Catalogo en  : {args.catalogo}")


if __name__ == "__main__":
    main()
