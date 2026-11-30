"""
Auditoria de separabilidad del catalogo.

Responde a la pregunta que decide si todo el proyecto es viable:
con muchas referencias, ¿son distinguibles entre si por su forma?
Si dos referencias distintas miden lo mismo, ningun algoritmo las separa,
y eso hay que saberlo ANTES de montar la banda definitiva.

Compara todas las piezas contra todas y reporta:
  - que pares se confunden (similitud por encima del umbral)
  - con cuanto margen se separan los que no se confunden
  - el mapa de calor completo, para ver la estructura de un vistazo

DESCRIPTOR
----------
IoU alineado a ESCALA FISICA: se rota cada pieza para que su eje principal
quede horizontal, se superponen sin normalizar el tamano y se prueban las 4
variantes (giro de 180 grados y los dos espejos, porque una pieza de cuero se
puede voltear). Es el unico descriptor que funciono: la forma NORMALIZADA no
discrimina (las piezas son casi todas rectangulos y tiras, y al quitarles el
tamano se vuelven indistinguibles), y los embeddings del backbone de SAM3
fallaron en los 3 pares verdaderos de las fotos.

PUENTE DE ESCALA ENTRE VIDEOS
-----------------------------
Los dos videos NO tienen la misma resolucion (960x540 y 1280x720), asi que
sus pixeles no son comparables. El puente se mide sobre el carril de la banda,
que es el mismo objeto fisico en los dos: 96 px en el video 1 y 128 px en el
video 2, o sea 0.750 -- que es exactamente 960/1280, el mismo encuadre
horizontal con distinta resolucion de sensor.

ESTO ES UN PUENTE ESTIMADO, NO UNA CALIBRACION. Sirve para esta auditoria;
para produccion hace falta la regla en el encuadre y trabajar en milimetros.
"""

import os
import json
import glob
import argparse
import itertools

import cv2
import numpy as np


# ============================================================
# CONFIGURACION
# ============================================================

#FUENTES = [
    #{"nombre": "V1", "dir": "resultados_video", "zoom": 3, "escala": 1.000},
    #{"nombre": "V2", "dir": "resultados_video2", "zoom": 3, "escala": 0.750},
#]


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

FUENTES = [
    {
        "nombre": "V1",
        "dir": os.path.join(BASE_DIR, "sam3", "resultados_video"),
        "zoom": 3,
        "escala": 1.000,
    },
    {
        "nombre": "V2",
        "dir": os.path.join(BASE_DIR, "sam3", "resultados_video2"),
        "zoom": 3,
        "escala": 0.750,
    },
]







SALIDA = "auditoria_separabilidad"

# Umbral de decision. Dos piezas por encima de esto se consideran la misma
# referencia. No esta calibrado todavia: el objetivo de esta auditoria es
# justamente ver donde cae el corte natural en los datos.
UMBRAL = 0.70


# ============================================================
# DESCRIPTOR
# ============================================================

def forma_canonica(mask):
    """
    Rota la mascara para que su eje principal quede horizontal y la recorta.
    NO cambia el tamano: dos piezas distintas tienen que seguir midiendo
    distinto despues de pasar por aqui.
    """

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

    if not contours:
        return None

    contour = max(contours, key=cv2.contourArea)

    (cx, cy), (w, h), angulo = cv2.minAreaRect(contour)

    if w < h:
        angulo += 90

    # lienzo con margen suficiente para que la rotacion no corte nada
    diag = int(np.hypot(*mask.shape)) + 8

    M = cv2.getRotationMatrix2D((cx, cy), angulo, 1.0)
    M[0, 2] += diag - cx
    M[1, 2] += diag - cy

    girada = cv2.warpAffine(mask, M, (diag * 2, diag * 2), flags=cv2.INTER_NEAREST)

    contours, _ = cv2.findContours(girada, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

    if not contours:
        return None

    x, y, bw, bh = cv2.boundingRect(max(contours, key=cv2.contourArea))

    return girada[y:y + bh, x:x + bw]


def iou_fisico(a, b):
    """
    IoU de dos formas canonicas superpuestas por su centro, SIN normalizar
    el tamano. Prueba las 4 variantes por si la pieza esta volteada.
    """

    variantes = [b, cv2.rotate(b, cv2.ROTATE_180), cv2.flip(b, 0), cv2.flip(b, 1)]

    H = max(a.shape[0], max(v.shape[0] for v in variantes))
    W = max(a.shape[1], max(v.shape[1] for v in variantes))

    def centrar(m):
        lienzo = np.zeros((H, W), np.uint8)
        y = (H - m.shape[0]) // 2
        x = (W - m.shape[1]) // 2
        lienzo[y:y + m.shape[0], x:x + m.shape[1]] = m
        return lienzo > 127

    A = centrar(a)

    mejor = 0.0
    for var in variantes:
        V = centrar(var)
        union = np.logical_or(A, V).sum()
        if union:
            mejor = max(mejor, np.logical_and(A, V).sum() / union)

    return float(mejor)


# ============================================================
# CARGA
# ============================================================

def cargar(fuentes):
    """Lee las mascaras de la mejor vista de cada pieza y las lleva a una escala comun."""

    piezas = []

    for f in fuentes:

        ruta_json = os.path.join(f["dir"], "conteo.json")
        if not os.path.exists(ruta_json):
            print(f"  AVISO: falta {ruta_json}, se omite {f['nombre']}")
            continue

        detalle = {v["id"]: v for v in json.load(open(ruta_json))["detalle"]}

        for p in sorted(glob.glob(os.path.join(f["dir"], "pieza_id*_mascara.png"))):

            oid = int(os.path.basename(p).split("id")[1][:3])
            info = detalle.get(oid)

            if info is None or info.get("medida") is None:
                continue

            m = cv2.imread(p, cv2.IMREAD_GRAYSCALE)

            # la mascara se guardo sobre el recorte ampliado; volver a pixeles
            # del video y despues al puente de escala comun
            k = f["escala"] / f["zoom"]
            m = cv2.resize(m, None, fx=k, fy=k, interpolation=cv2.INTER_NEAREST)

            forma = forma_canonica(m)
            if forma is None:
                continue

            med = info["medida"]

            piezas.append({
                "clave": f"{f['nombre']}-{oid:02d}",
                "fuente": f["nombre"],
                "forma": forma,
                "largo": med["largo"] * f["escala"],
                "ancho": med["ancho"] * f["escala"],
                "area": med["area"] * f["escala"] ** 2,
            })

    return piezas


# ============================================================
# PROGRAMA
# ============================================================

def main():

    ap = argparse.ArgumentParser()
    ap.add_argument("--umbral", type=float, default=UMBRAL)
    ap.add_argument("--salida", default=SALIDA)
    args = ap.parse_args()

    print("=" * 74)
    print("AUDITORIA DE SEPARABILIDAD")
    print("=" * 74)

    piezas = cargar(FUENTES)
    n = len(piezas)

    print(f"\nPiezas cargadas: {n}")
    for p in piezas:
        print(f"  {p['clave']}  {p['largo']:6.0f} x {p['ancho']:5.0f} px   area {p['area']:8.0f}")

    if n < 2:
        print("\nHacen falta al menos 2 piezas.")
        return

    # ------------------------------------------------------------
    # matriz de similitud
    # ------------------------------------------------------------

    S = np.eye(n)

    for i, j in itertools.combinations(range(n), 2):
        s = iou_fisico(piezas[i]["forma"], piezas[j]["forma"])
        S[i, j] = S[j, i] = s

    # ------------------------------------------------------------
    # vecino mas parecido de cada pieza
    # ------------------------------------------------------------

    print("\n" + "=" * 74)
    print("VECINO MAS PARECIDO DE CADA PIEZA")
    print("=" * 74)
    print(f"\n{'pieza':>7} {'mas parecida':>14} {'similitud':>10} "
          f"{'2a':>14} {'sim':>7} {'margen':>8}")

    for i, p in enumerate(piezas):
        orden = np.argsort(-S[i])
        orden = [j for j in orden if j != i]
        j1, j2 = orden[0], orden[1]
        margen = S[i, j1] - S[i, j2]
        marca = "  <-- CONFUSION" if S[i, j1] >= args.umbral else ""
        print(f"{p['clave']:>7} {piezas[j1]['clave']:>14} {S[i, j1]:>10.3f} "
              f"{piezas[j2]['clave']:>14} {S[i, j2]:>7.3f} {margen:>8.3f}{marca}")

    # ------------------------------------------------------------
    # pares por encima del umbral, separados por origen
    # ------------------------------------------------------------

    dentro, cruzados = [], []

    for i, j in itertools.combinations(range(n), 2):
        par = (S[i, j], piezas[i]["clave"], piezas[j]["clave"])
        if piezas[i]["fuente"] == piezas[j]["fuente"]:
            dentro.append(par)
        else:
            cruzados.append(par)

    dentro.sort(reverse=True)
    cruzados.sort(reverse=True)

    print("\n" + "=" * 74)
    print("PARES MAS PARECIDOS")
    print("=" * 74)

    print(f"\nDENTRO del mismo video ({len(dentro)} pares) "
          f"-- aqui SI puede haber repeticiones reales:")
    for s, a, b in dentro[:8]:
        print(f"   {a} vs {b}   {s:.3f}" + ("   <-- por encima del umbral" if s >= args.umbral else ""))

    print(f"\nENTRE videos distintos ({len(cruzados)} pares) "
          f"-- NO hay piezas repetidas, todos deberian rechazarse:")
    for s, a, b in cruzados[:8]:
        print(f"   {a} vs {b}   {s:.3f}" + ("   <-- FALSO POSITIVO" if s >= args.umbral else ""))

    falsos = sum(1 for s, _, _ in cruzados if s >= args.umbral)

    # ------------------------------------------------------------
    # veredicto
    # ------------------------------------------------------------

    print("\n" + "=" * 74)
    print("VEREDICTO")
    print("=" * 74)

    mejor_cruzado = cruzados[0][0] if cruzados else 0.0
    mejor_dentro = dentro[0][0] if dentro else 0.0

    print(f"\nUmbral usado                          : {args.umbral:.2f}")
    print(f"Par mas parecido ENTRE videos          : {mejor_cruzado:.3f}  "
          f"(es el falso positivo mas peligroso)")
    print(f"Par mas parecido DENTRO de un video    : {mejor_dentro:.3f}")
    print(f"Falsos positivos entre videos          : {falsos} de {len(cruzados)}")
    print(f"\nTecho de umbral seguro                 : {mejor_cruzado:.3f}")
    print("   Cualquier umbral por debajo de ese numero empieza a confundir")
    print("   referencias que sabemos que son distintas.")

    # ------------------------------------------------------------
    # mapa de calor
    # ------------------------------------------------------------

    os.makedirs(args.salida, exist_ok=True)

    celda = 46
    img = np.zeros((n * celda + 90, n * celda + 90, 3), np.uint8)
    img[:] = 255

    for i in range(n):
        for j in range(n):
            v = S[i, j] if i != j else 1.0
            color = cv2.applyColorMap(
                np.array([[int(v * 255)]], np.uint8), cv2.COLORMAP_VIRIDIS)[0, 0]
            y, x = 90 + i * celda, 90 + j * celda
            cv2.rectangle(img, (x, y), (x + celda - 2, y + celda - 2),
                          tuple(int(c) for c in color), -1)
            if i != j:
                tono = (255, 255, 255) if v < 0.5 else (0, 0, 0)
                cv2.putText(img, f"{v:.2f}", (x + 3, y + celda // 2 + 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.38, tono, 1)

    for i, p in enumerate(piezas):
        cv2.putText(img, p["clave"], (4, 90 + i * celda + celda // 2 + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1)
        cv2.putText(img, p["clave"], (90 + i * celda + 2, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1)

    ruta = os.path.join(args.salida, "matriz_similitud.png")
    cv2.imwrite(ruta, img)

    with open(os.path.join(args.salida, "separabilidad.json"), "w") as f:
        json.dump({
            "umbral": args.umbral,
            "piezas": [{k: v for k, v in p.items() if k != "forma"} for p in piezas],
            "matriz": S.tolist(),
            "mejor_par_entre_videos": mejor_cruzado,
            "falsos_positivos": falsos,
        }, f, indent=2, default=float)

    print(f"\nMapa de calor: {ruta}")


if __name__ == "__main__":
    main()
