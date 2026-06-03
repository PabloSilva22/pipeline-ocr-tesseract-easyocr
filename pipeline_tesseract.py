"""
Etapas:
  1. Carregamento da imagem
  2. Pré-processamento (escala de cinza, filtros, limiarização)
  3. Detecção e segmentação da placa (contornos + heurísticas geométricas)
  4. OCR com Tesseract
  5. Exportação dos resultados em .txt
"""

import cv2
import numpy as np
import pytesseract
import os
import re
from pathlib import Path

# ── Configurações ──────────────────────────────────────────────────────────────
IMG_DIR    = Path("/mnt/user-data/uploads")
OUT_DIR    = Path("/C:/imagens/lpr_pipeline/results")
CROP_DIR   = Path("/C:/imagens/lpr_pipeline/plates_cropped")
RESULT_TXT = OUT_DIR / "tesseract_results.txt"

# Configuração do Tesseract: modo página 7 (linha única), apenas alfanum
TESS_CONFIG = r"--oem 3 --psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"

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
      - Filtro bilateral (preserva bordas e reduz ruído)
      - Equalização CLAHE (melhora contraste local)
      - Detecção de bordas Canny
      - Dilatação para fechar lacunas nos contornos
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # Filtro bilateral: preserva transições nítidas (letras/borda da placa)
    blur = cv2.bilateralFilter(gray, 11, 17, 17)
    # CLAHE: equalização adaptativa de histograma por blocos locais
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(blur)
    # Canny: detecta bordas; limiares heuristicamente ajustados para placas
    edges = cv2.Canny(enhanced, 50, 200)
    # Dilatação: conecta bordas fragmentadas para formar retângulos fechados
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    dilated = cv2.dilate(edges, kernel, iterations=1)
    return dilated


def find_plate_contour(edges: np.ndarray, img_shape: tuple):
    """
    Localiza o contorno que mais se assemelha a uma placa veicular.
    Critérios:
      - Contorno convexo aproximado por quadrilátero
      - Razão largura/altura entre 2.5 e 6.0 (proporção típica de placa BR)
      - Área mínima proporcional à imagem (evita falsos positivos pequenos)
    Retorna o bounding rect (x, y, w, h) ou None se não encontrado.
    """
    h_img, w_img = img_shape[:2]
    min_area = (w_img * h_img) * 0.005   # pelo menos 0.5% da área total

    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    # Ordena pelos maiores contornos (candidatos mais prováveis primeiro)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:30]

    best = None
    best_score = 0

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        # Aproxima o contorno a um polígono
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.018 * peri, True)

        # Aceita quadriláteros (4 a 6 vértices após aproximação)
        if len(approx) < 4 or len(approx) > 6:
            continue

        x, y, w, h = cv2.boundingRect(approx)
        if h == 0:
            continue
        ratio = w / h
        # Placas brasileiras têm razão ~4.5:1 (Mercosul) a ~3.5:1 (antigas)
        if not (2.2 <= ratio <= 6.5):
            continue

        # Score: favorece contornos com razão próxima ao ideal e maior área
        score = area * (1 - abs(ratio - 4.5) / 4.5)
        if score > best_score:
            best_score = score
            best = (x, y, w, h)

    return best


def crop_plate(img: np.ndarray, rect, padding: int = 5) -> np.ndarray:
    """Recorta a região da placa com pequena margem de segurança."""
    x, y, w, h = rect
    h_img, w_img = img.shape[:2]
    x1 = max(0, x - padding)
    y1 = max(0, y - padding)
    x2 = min(w_img, x + w + padding)
    y2 = min(h_img, y + h + padding)
    return img[y1:y2, x1:x2]


def enhance_plate(crop: np.ndarray) -> np.ndarray:
    """
    Pré-processamento adicional aplicado apenas ao recorte da placa:
      - Redimensionamento para altura padrão (melhora OCR)
      - Escala de cinza + CLAHE
      - Limiarização adaptativa (Otsu) para binarização
      - Remoção de ruído morfológico
    """
    # Altura alvo de 80px mantendo proporção
    target_h = 80
    scale = target_h / crop.shape[0]
    crop_resized = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    gray = cv2.cvtColor(crop_resized, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    enhanced = clahe.apply(gray)

    # Otsu: limiar global ótimo calculado automaticamente
    _, binary = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Abertura morfológica: remove pequenos ruídos brancos (salt noise)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

    return cleaned


def run_tesseract(plate_img: np.ndarray) -> str:
    """
    Executa o Tesseract sobre a imagem da placa.
    Testa em positivo e negativo (placa clara ou escura) e retorna o melhor.
    """
    results = []
    for img_variant in [plate_img, cv2.bitwise_not(plate_img)]:
        text = pytesseract.image_to_string(img_variant, config=TESS_CONFIG).strip()
        # Remove caracteres não alfanuméricos residuais
        text = re.sub(r"[^A-Z0-9]", "", text.upper())
        results.append(text)
    # Prefere o resultado com comprimento mais próximo de 7 (padrão Mercosul)
    results.sort(key=lambda t: abs(len(t) - 7))
    return results[0] if results else ""


def process_image(img_path: Path) -> dict:
    """Pipeline completo para uma imagem."""
    img = load_image(img_path)
    edges = preprocess(img)
    rect = find_plate_contour(edges, img.shape)

    result = {"file": img_path.name, "plate_found": False, "text": ""}

    if rect is not None:
        crop = crop_plate(img, rect)
        enhanced = enhance_plate(crop)
        text = run_tesseract(enhanced)
        result.update({"plate_found": True, "text": text})
        # Salva o recorte da placa para inspeção visual
        save_path = CROP_DIR / f"tess_{img_path.stem}.jpg"
        cv2.imwrite(str(save_path), crop)
    else:
        # Fallback: aplica OCR diretamente na imagem inteira (recortando a metade inferior)
        h = img.shape[0]
        fallback = img[h // 2:, :]
        enhanced = enhance_plate(fallback)
        text = run_tesseract(enhanced)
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

    # Salva arquivo de resultados
    with open(RESULT_TXT, "w", encoding="utf-8") as f:
        f.write("RESULTADOS — Tesseract OCR\n")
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
