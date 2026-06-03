"""
Etapas:
  1. Carregamento da imagem
  2. Pré-processamento (escala de cinza, filtros, limiarização)
  3. Detecção e segmentação da placa (contornos + heurísticas geométricas)
  4. OCR com EasyOCR
  5. Exportação dos resultados em .txt
"""

import cv2
import numpy as np
import easyocr
import os
import re
from pathlib import Path

# ── Configurações ──────────────────────────────────────────────────────────────
IMG_DIR    = Path("/mnt/user-data/uploads")
OUT_DIR    = Path("/C:/imagens/lpr_pipeline/results")
CROP_DIR   = Path("/C:/imagens/lpr_pipeline/plates_cropped")
RESULT_TXT = OUT_DIR / "easyocr_results.txt"

# Inicializa o leitor EasyOCR uma única vez
# Suporte a inglês e português; gpu=False para compatibilidade universal
print("Carregando modelo EasyOCR...")
reader = easyocr.Reader(["en"], gpu=False, verbose=False)
print("Modelo carregado.\n")

# ── Funções auxiliares ─────────────────────────────────────────────────────────

def load_image(path: str) -> np.ndarray:
    """Carrega imagem e redimensiona para largura máxima de 1280px."""
    img = cv2.imread(str(path))
    h, w = img.shape[:2]
    if w > 1280:
        scale = 1280 / w
        img = cv2.resize(img, (1280, int(h * scale)), interpolation=cv2.INTER_AREA)
    return img


def preprocess(img: np.ndarray) -> np.ndarray:
    """
    Pré-processamento para realce da placa:
      - Conversão para escala de cinza
      - Filtro bilateral (preserva bordas, reduz ruído)
      - Equalização CLAHE (melhora contraste local)
      - Detecção de bordas Canny
      - Dilatação para fechar lacunas
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.bilateralFilter(gray, 11, 17, 17)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(blur)
    edges = cv2.Canny(enhanced, 50, 200)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    dilated = cv2.dilate(edges, kernel, iterations=1)
    return dilated


def find_plate_contour(edges: np.ndarray, img_shape: tuple):
    """
    Localiza o contorno com maior semelhança geométrica a uma placa BR.
    Critérios:
      - Quadrilátero (4–6 vértices após aproximação poligonal)
      - Razão largura/altura entre 2.2 e 6.5
      - Área mínima de 0.5% da imagem
    Retorna (x, y, w, h) ou None.
    """
    h_img, w_img = img_shape[:2]
    min_area = (w_img * h_img) * 0.005

    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:30]

    best = None
    best_score = 0

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.018 * peri, True)
        if len(approx) < 4 or len(approx) > 6:
            continue
        x, y, w, h = cv2.boundingRect(approx)
        if h == 0:
            continue
        ratio = w / h
        if not (2.2 <= ratio <= 6.5):
            continue
        score = area * (1 - abs(ratio - 4.5) / 4.5)
        if score > best_score:
            best_score = score
            best = (x, y, w, h)

    return best


def crop_plate(img: np.ndarray, rect, padding: int = 5) -> np.ndarray:
    """Recorta a região da placa com pequena margem."""
    x, y, w, h = rect
    h_img, w_img = img.shape[:2]
    x1 = max(0, x - padding)
    y1 = max(0, y - padding)
    x2 = min(w_img, x + w + padding)
    y2 = min(h_img, y + h + padding)
    return img[y1:y2, x1:x2]


def enhance_plate_for_easyocr(crop: np.ndarray) -> np.ndarray:
    """
    Pré-processamento do recorte para EasyOCR.
    EasyOCR performa melhor com imagens coloridas ou em escala de cinza
    com boa resolução — evitamos binarização agressiva aqui.
      - Redimensionamento para altura de 100px (maior que Tesseract)
      - Denoising suave
      - CLAHE para contraste
    """
    target_h = 100
    scale = target_h / crop.shape[0]
    resized = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    # Denoising suave: mantém textura sem destruir detalhes das letras
    denoised = cv2.fastNlMeansDenoisingColored(resized, None, 10, 10, 7, 21)

    gray = cv2.cvtColor(denoised, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    enhanced = clahe.apply(gray)

    # Retorna em BGR pois EasyOCR aceita imagem colorida ou gray
    return enhanced


def run_easyocr(plate_img: np.ndarray) -> str:
    """
    Executa EasyOCR sobre a imagem da placa.
    - allowlist: apenas caracteres alfanuméricos válidos em placas BR
    - detail=1: retorna bounding boxes + confiança (usamos para filtrar)
    - paragraph=False: trata cada bloco de texto independentemente
    """
    allowlist = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    results = reader.readtext(
        plate_img,
        allowlist=allowlist,
        detail=1,
        paragraph=False,
        width_ths=0.9,       # agrupa caixas horizontais próximas
        height_ths=0.5,
    )

    if not results:
        return ""

    # Filtra detecções com confiança >= 0.2
    texts = [
        re.sub(r"[^A-Z0-9]", "", text.upper())
        for (_, text, conf) in results
        if conf >= 0.2
    ]

    # Concatena e retorna; preferência para resultado com ~7 chars (Mercosul)
    combined = "".join(texts)
    # Se muito longo (ruído), tenta retornar o fragmento mais longo e plausível
    if len(combined) > 10:
        parts = sorted(texts, key=lambda t: abs(len(t) - 7))
        combined = parts[0] if parts else combined[:7]

    return combined


def process_image(img_path: Path) -> dict:
    """Pipeline completo para uma imagem."""
    img = load_image(img_path)
    edges = preprocess(img)
    rect = find_plate_contour(edges, img.shape)

    result = {"file": img_path.name, "plate_found": False, "text": ""}

    if rect is not None:
        crop = crop_plate(img, rect)
        enhanced = enhance_plate_for_easyocr(crop)
        text = run_easyocr(enhanced)
        result.update({"plate_found": True, "text": text})
        save_path = CROP_DIR / f"easy_{img_path.stem}.jpg"
        cv2.imwrite(str(save_path), crop)
    else:
        # Fallback: metade inferior da imagem
        h = img.shape[0]
        fallback = img[h // 2:, :]
        enhanced = enhance_plate_for_easyocr(fallback)
        text = run_easyocr(enhanced)
        result.update({"plate_found": False, "text": text})

    return result


# ── Execução principal ─────────────────────────────────────────────────────────

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CROP_DIR.mkdir(parents=True, exist_ok=True)

    images = sorted(IMG_DIR.glob("*.JPG")) + sorted(IMG_DIR.glob("*.jpg"))
    print(f"Imagens encontradas: {len(images)}\n")

    all_results = []
    for img_path in images:
        res = process_image(img_path)
        status = "✓" if res["plate_found"] else "~"
        print(f"  [{status}] {res['file']:<15} → {res['text']}")
        all_results.append(res)

    with open(RESULT_TXT, "w", encoding="utf-8") as f:
        f.write("RESULTADOS — EasyOCR\n")
        f.write("=" * 40 + "\n\n")
        for r in all_results:
            status = "PLACA DETECTADA" if r["plate_found"] else "FALLBACK"
            f.write(f"Arquivo : {r['file']}\n")
            f.write(f"Status  : {status}\n")
            f.write(f"Texto   : {r['text']}\n")
            f.write("-" * 40 + "\n")

    print(f"\nResultados salvos em: {RESULT_TXT}")


if __name__ == "__main__":
    main()
