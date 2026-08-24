import cv2
import numpy as np
import glob
import os

from scipy.optimize import linear_sum_assignment

# ============================================================
# CONFIGURACIÓN
# ============================================================

ruta_img1 = "resultados/mascara_*.png"
ruta_img2 = "resultados_img2/mascara_*.png"

# Umbral de aceptación: por debajo de esto la pieza se declara
# "sin pareja" en lugar de forzar un match falso.
UMBRAL_MATCH = 0.55

# Tolerancia relativa de tamaño (log-scale) tras corregir la escala
# global entre las dos fotos. 0.08 ~ +/- 8% de diferencia.
TOLERANCIA_TAMANO = 0.08


# ============================================================
# CARACTERÍSTICAS DE UNA MÁSCARA
# ============================================================

def cargar_pieza(path):

    mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

    if mask is None:
        print(f"No se pudo leer: {path}")
        return None

    _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_NONE
    )

    if not contours:
        return None

    contour = max(contours, key=cv2.contourArea)

    area = float(cv2.contourArea(contour))
    perimetro = float(cv2.arcLength(contour, True))

    # Rectángulo rotado: largo y ancho reales, independientes
    # de cómo esté girada la pieza sobre la mesa.
    (_, _), (w, h), _ = cv2.minAreaRect(contour)

    largo = max(w, h)
    ancho = min(w, h)

    area_hull = float(cv2.contourArea(cv2.convexHull(contour)))

    # Hu moments (solo informativos, ver nota al final)
    hu = cv2.HuMoments(cv2.moments(contour)).flatten()
    hu_log = -np.sign(hu) * np.log10(np.abs(hu) + 1e-30)

    return {
        "nombre": os.path.basename(path).replace(".png", ""),
        "mask": mask,
        "area": area,
        "perimetro": perimetro,
        "largo": largo,
        "ancho": ancho,
        "elongacion": largo / max(ancho, 1e-6),
        "extent": area / max(largo * ancho, 1e-6),
        "solidez": area / max(area_hull, 1e-6),
        "circularidad": 4 * np.pi * area / max(perimetro ** 2, 1e-6),
        "hu_log": hu_log,
    }


# ============================================================
# NORMALIZACIÓN: girar la pieza a su orientación canónica
# ============================================================

def forma_canonica(mask, lienzo=256):
    """
    Rota la máscara para que su eje principal quede horizontal
    y la recorta. Así dos fotos de la misma pieza en distinta
    posición quedan superponibles.
    """

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_NONE
    )

    contour = max(contours, key=cv2.contourArea)

    (cx, cy), (w, h), angulo = cv2.minAreaRect(contour)

    if w < h:
        angulo += 90

    M = cv2.getRotationMatrix2D((cx, cy), angulo, 1.0)

    M[0, 2] += lienzo * 1.5 - cx
    M[1, 2] += lienzo * 1.5 - cy

    girada = cv2.warpAffine(
        mask,
        M,
        (lienzo * 3, lienzo * 3),
        flags=cv2.INTER_NEAREST
    )

    contours, _ = cv2.findContours(
        girada,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_NONE
    )

    c = max(contours, key=cv2.contourArea)

    x, y, bw, bh = cv2.boundingRect(c)

    return girada[y:y + bh, x:x + bw]


def iou_alineado(mask1, mask2, lado=192):
    """
    Superpone las dos formas ya canonizadas y devuelve el IoU.
    Prueba las 4 variantes (giro de 180° y espejo) porque una
    pieza de cuero se puede voltear entre foto y foto.
    """

    a = forma_canonica(mask1)
    b = forma_canonica(mask2)

    a = cv2.resize(a, (lado, lado), interpolation=cv2.INTER_NEAREST) > 127

    mejor = 0.0

    variantes = [
        b,
        cv2.rotate(b, cv2.ROTATE_180),
        cv2.flip(b, 0),
        cv2.flip(b, 1),
    ]

    for var in variantes:

        v = cv2.resize(var, (lado, lado), interpolation=cv2.INTER_NEAREST) > 127

        inter = np.logical_and(a, v).sum()
        union = np.logical_or(a, v).sum()

        if union > 0:
            mejor = max(mejor, inter / union)

    return mejor


# ============================================================
# ESCALA GLOBAL ENTRE LAS DOS FOTOS
# ============================================================

def estimar_escala(piezas1, piezas2):
    """
    Las dos fotos no están tomadas a la misma distancia, así que
    las áreas en píxeles NO son comparables directamente.
    Estimamos el factor con la mediana de sqrt(A2/A1) sobre los
    pares cuya forma (elongación y extent) ya es compatible.
    """

    ratios = []

    for a in piezas1:
        for b in piezas2:

            mismo_alargamiento = abs(
                np.log(a["elongacion"] / b["elongacion"])
            ) < 0.10

            mismo_relleno = abs(a["extent"] - b["extent"]) < 0.05

            if mismo_alargamiento and mismo_relleno:
                ratios.append(np.sqrt(b["area"] / a["area"]))

    if not ratios:
        print("  Aviso: no hay pares compatibles, se asume escala 1.0")
        return 1.0

    return float(np.median(ratios))


# ============================================================
# CARGAR MÁSCARAS
# ============================================================

print("=" * 70)
print("COMPARACIÓN DE FORMAS")
print("=" * 70)

piezas1 = [p for p in (cargar_pieza(f) for f in sorted(glob.glob(ruta_img1))) if p]
piezas2 = [p for p in (cargar_pieza(f) for f in sorted(glob.glob(ruta_img2))) if p]

print(f"\nImagen 1: {len(piezas1)} piezas")
print(f"Imagen 2: {len(piezas2)} piezas")


def imprimir_tabla(titulo, piezas):

    print("\n" + "=" * 70)
    print(titulo)
    print("=" * 70)
    print(f"{'ID':>4}  {'area':>9} {'largo':>8} {'ancho':>7} "
          f"{'elong':>6} {'extent':>7} {'solidez':>8} {'circul':>7}")

    for i, p in enumerate(piezas):
        print(f"{i+1:>4}  {p['area']:9.0f} {p['largo']:8.1f} {p['ancho']:7.1f} "
              f"{p['elongacion']:6.2f} {p['extent']:7.3f} "
              f"{p['solidez']:8.3f} {p['circularidad']:7.4f}")


imprimir_tabla("CARACTERÍSTICAS IMAGEN 1", piezas1)
imprimir_tabla("CARACTERÍSTICAS IMAGEN 2", piezas2)


# ============================================================
# ESCALA
# ============================================================

print("\n" + "=" * 70)
print("ESCALA ENTRE LAS DOS FOTOS")
print("=" * 70)

escala = estimar_escala(piezas1, piezas2)

print(f"\nFactor img2/img1 = {escala:.4f}")
print("(si fuera muy distinto de 1.0, las fotos no están a la misma distancia)")


# ============================================================
# MATRIZ DE SIMILITUD
# ============================================================

print("\n" + "=" * 70)
print("MATRIZ DE SIMILITUD  (IoU alineado x penalización de tamaño)")
print("=" * 70)

similitud = np.zeros((len(piezas1), len(piezas2)))

for i, a in enumerate(piezas1):
    for j, b in enumerate(piezas2):

        # Penalización por diferencia de tamaño una vez corregida
        # la escala global. Es lo que separa dos piezas de la misma
        # forma pero distinto tamaño.
        r_largo = np.log((a["largo"] * escala) / b["largo"])
        r_ancho = np.log((a["ancho"] * escala) / b["ancho"])

        penalizacion = np.exp(
            -(r_largo ** 2 + r_ancho ** 2) / (2 * TOLERANCIA_TAMANO ** 2)
        )

        similitud[i, j] = iou_alineado(a["mask"], b["mask"]) * penalizacion

print("\n" + " " * 8 + "".join(f"{j+1:>8}" for j in range(len(piezas2))))

for i in range(len(piezas1)):
    print(f"  ID {i+1:>2}  " + "".join(f"{v:8.3f}" for v in similitud[i]))


# ============================================================
# ASIGNACIÓN ÓPTIMA (una pieza -> una pieza)
# ============================================================

print("\n" + "=" * 70)
print("MATCHING IMAGEN 1 <-> IMAGEN 2")
print("=" * 70)

filas, columnas = linear_sum_assignment(-similitud)

emparejadas1 = set()
emparejadas2 = set()

print()

for i, j in zip(filas, columnas):

    score = similitud[i, j]

    if score >= UMBRAL_MATCH:

        emparejadas1.add(i)
        emparejadas2.add(j)

        # Segundo mejor candidato: margen de confianza
        otros = np.delete(similitud[i], j)
        segundo = otros.max() if otros.size else 0.0

        print(f"  MATCH   img1 ID {i+1}  <->  img2 ID {j+1}   "
              f"score={score:.3f}   (2º mejor {segundo:.3f})")

print()

for i in range(len(piezas1)):
    if i not in emparejadas1:
        print(f"  SIN PAREJA   img1 ID {i+1}  "
              f"(no aparece en la imagen 2)")

for j in range(len(piezas2)):
    if j not in emparejadas2:
        print(f"  NUEVA        img2 ID {j+1}  "
              f"(no aparece en la imagen 1)")

print("\n" + "=" * 70)
print(f"Emparejadas: {len(emparejadas1)} | "
      f"Solo en img1: {len(piezas1) - len(emparejadas1)} | "
      f"Solo en img2: {len(piezas2) - len(emparejadas2)}")
print("=" * 70)
