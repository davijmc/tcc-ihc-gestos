#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
interface_bench.py — Plataforma Guiada de Benchmark Experimental (TCC UNIFEI)

Fluxo completo para validação experimental dos 5 gestos do TCC:
1. Aprendizado guiado dos 5 gestos de benchmark (salvos em pasta dedicada, sendo
   opcional reaprender nas próximas execuções ou recalibrar gestos individuais).
2. Seleção prévia do Cenário Ambiental (A, B ou C) com legenda explicativa das
   condições de iluminação e fundo (conforme Seção 3.5.1 da Monografia).
3. Configuração dos parâmetros experimentais (quantidade de repetições por gesto,
   limiar tau, confiança mínima, quadros de confirmação, tempos e ordem).
4. Execução guiada em tela: instrui cada tentativa, avalia pelo classificador
   híbrido (RMSE + Cosseno), salva print da interface com a legenda do resultado
   e sufixo `_true.png` / `_false.png` no nome do arquivo, e grava CSV detalhado
   (index, gesto esperado/identificado, resultado true/false, tempo de inferência,
   distância E, confiança, etc.) + matriz de confusão (incluindo rejeições) e
   intervalo de confiança de 95% de Wilson.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENCV_LOG_LEVEL", "FATAL")
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")

import csv
import ctypes
from ctypes import wintypes
from datetime import datetime
import json
import math
from pathlib import Path
import random
import re
import statistics
import threading
import time
from tkinter import filedialog, messagebox
from typing import Dict, List, Optional, Tuple

import customtkinter as ctk
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageGrab

from app import (
    CAMERA_RECONNECT_DELAY,
    CAMERA_SCAN_TIMEOUT,
    COLORS,
    CameraStream,
    probe_available_cameras,
)
from gesture_classifier import GestureClassifier
from gesture_recognition import (
    MEDIAPIPE_AVAILABLE,
    HandGestureRecognizer,
    landmarks_to_list,
)

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_BENCH_DIR = SCRIPT_DIR / "benchmark_tcc"

# Os 5 gestos estáticos oficiais do protocolo experimental (Cap. 4 da Monografia)
BENCH_GESTURES: List[Dict[str, str]] = [
    {
        "code": "OPEN_HAND",
        "label": "Mão Aberta",
        "short": "Mao_Aberta",
        "tip": "Estenda e abra todos os 5 dedos com a palma visível para a câmera.",
    },
    {
        "code": "FIST",
        "label": "Punho Fechado",
        "short": "Punho_Fechado",
        "tip": "Feche totalmente os 5 dedos formando um punho firme.",
    },
    {
        "code": "POINTING",
        "label": "Indicador Apontando",
        "short": "Indicador_Apontando",
        "tip": "Mantenha apenas o dedo indicador estendido para cima e dobre os demais.",
    },
    {
        "code": "PEACE",
        "label": "Gesto de Paz / V",
        "short": "Gesto_Paz_V",
        "tip": "Estenda os dedos indicador e médio separados em formato de 'V'.",
    },
    {
        "code": "PINCH",
        "label": "Pinça Indicador-Polegar",
        "short": "Pinca_Indicador_Polegar",
        "tip": "Una as pontas do polegar e do indicador formando uma pinça visível.",
    },
]

# Cenários ambientais conforme Seção 3.5.1 da Monografia
SCENARIOS: Dict[str, Dict[str, str]] = {
    "A": {
        "name": "Cenário A — Controlado e Ideal",
        "badge": "CENÁRIO A (IDEAL)",
        "color": "#10B981",
        "bg": "#063729",
        "legend": (
            "Iluminação artificial difusa e homogênea em ambiente fechado, sem sombras fortes "
            "sobre a mão, com o operador diante de parede/fundo uniforme de alto contraste em "
            "relação à pele.\n• Meta da hipótese: TPR ≥ 95% e latência por quadro < 100 ms."
        ),
    },
    "B": {
        "name": "Cenário B — Penumbra e Luz Lateral",
        "badge": "CENÁRIO B (PENUMBRA / LUZ LATERAL)",
        "color": "#F59E0B",
        "bg": "#3B2806",
        "legend": (
            "Ambiente com entrada de luz lateral assimétrica (ex.: janela lateral provocando "
            "sombras parciais sobre a palma da mão), posicionado diante de fundo de escritório "
            "comum com móveis e estantes.\n• Objetivo: teste de robustez sob iluminação assimétrica."
        ),
    },
    "C": {
        "name": "Cenário C — Adverso e Complexo",
        "badge": "CENÁRIO C (ADVERSO / COMPLEXO)",
        "color": "#EF4444",
        "bg": "#3F1116",
        "legend": (
            "Baixa luminosidade geral e fundo heterogêneo contendo superfícies amadeiradas/"
            "texturizadas e/ou movimentação secundária no campo de visão da lente.\n"
            "• Objetivo: teste de estresse ambiental nos limites do sensor RGB."
        ),
    },
}

ORDER_MODES = {
    "Alternada (Ciclo 1–5)": "cycle",
    "Embaralhada (Aleatória)": "shuffle",
    "Sequencial em Blocos": "blocks",
}

CSV_COLUMNS = [
    "index",
    "cenario",
    "operador",
    "gesto_esperado",
    "gesto_identificado",
    "resultado",
    "tempo_inferencia_ms",
    "tempo_classificacao_ms",
    "tempo_pipeline_ms",
    "tempo_acionamento_ms",
    "distancia_e",
    "confianca",
    "limiar_tau",
    "quadros_confirmacao",
    "arquivo_print",
    "timestamp",
]


def safe_slug(text: str) -> str:
    """Converte texto livre para slug seguro em nomes de arquivo."""
    trans = str.maketrans(
        "áàâãäéèêëíìîïóòôõöúùûüçÁÀÂÃÄÉÈÊËÍÌÎÏÓÒÔÕÖÚÙÛÜÇ",
        "aaaaaeeeeiiiiooooouuuucAAAAAEEEEIIIIOOOOOUUUUC",
    )
    cleaned = (text or "").translate(trans)
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", cleaned).strip("_")
    return cleaned or "item"


def wilson_ci_95(successes: int, total: int) -> Tuple[float, float]:
    """Calcula o Intervalo de Confiança de 95% pelo método de Wilson (em %)."""
    if total <= 0:
        return 0.0, 0.0
    z = 1.959963984540054
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (
        z
        * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)
        / denom
    )
    return max(0.0, (center - half) * 100.0), min(100.0, (center + half) * 100.0)


def _load_pil_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    candidates = (
        ["segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"]
        if bold
        else ["segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"]
    )
    for name in candidates:
        try:
            return ImageFont.truetype(name, size)
        except Exception:
            continue
    return ImageFont.load_default()


def build_trial_schedule(
    gestures: List[Dict[str, str]], reps_per_gesture: int, mode_key: str, seed: Optional[int] = None
) -> List[Dict[str, str]]:
    """Monta a fila de tentativas conforme a ordem escolhida."""
    reps = max(1, int(reps_per_gesture))
    if mode_key == "blocks":
        schedule: List[Dict[str, str]] = []
        for g in gestures:
            schedule.extend([g] * reps)
        return schedule

    if mode_key == "shuffle":
        rng = random.Random(seed)
        schedule = []
        # Embaralha em rodadas para equilibrar progresso e evitar repetições longas
        for _ in range(reps):
            block = list(gestures)
            rng.shuffle(block)
            if schedule and len(block) > 1 and block[0]["code"] == schedule[-1]["code"]:
                block[0], block[-1] = block[-1], block[0]
            schedule.extend(block)
        return schedule

    # Padrão: ciclo alternado 1..5 repetido N vezes
    schedule = []
    for _ in range(reps):
        schedule.extend(gestures)
    return schedule


def compute_session_summary(
    rows: List[dict],
    scenario_key: str,
    operator: str,
    threshold: float,
    min_confidence: float,
    confirmation_frames: int,
) -> dict:
    """Consolida acurácia, IC 95% de Wilson, matriz de confusão (com REJEITADO) e latências."""
    labels = [g["label"] for g in BENCH_GESTURES]
    pred_cols = labels + ["REJEITADO"]
    cm: Dict[str, Dict[str, int]] = {
        lbl: {col: 0 for col in pred_cols} for lbl in labels
    }

    for r in rows:
        exp = r["gesto_esperado"]
        pred = r["gesto_identificado"]
        if exp not in cm:
            continue
        col = pred if pred in labels else "REJEITADO"
        cm[exp][col] += 1

    total = len(rows)
    correct = sum(1 for r in rows if r["resultado"] == "true")
    tpr_global = (correct / total * 100.0) if total > 0 else 0.0
    ci_lo, ci_hi = wilson_ci_95(correct, total)

    per_gesture = {}
    fpr_list = []
    for lbl in labels:
        n_cls = sum(cm[lbl].values())
        tp = cm[lbl][lbl]
        fp = sum(cm[other][lbl] for other in labels if other != lbl)
        neg_total = sum(sum(cm[other].values()) for other in labels if other != lbl)
        tn = max(0, neg_total - fp)
        tpr_c = (tp / n_cls * 100.0) if n_cls > 0 else 0.0
        fpr_c = (fp / neg_total * 100.0) if neg_total > 0 else 0.0
        g_lo, g_hi = wilson_ci_95(tp, n_cls)
        if neg_total > 0:
            fpr_list.append(fpr_c)
        per_gesture[lbl] = {
            "N": n_cls,
            "TP": tp,
            "FP": fp,
            "TN": tn,
            "REJEITADO": cm[lbl]["REJEITADO"],
            "TPR_pct": round(tpr_c, 2),
            "FPR_fechado_pct": round(fpr_c, 2),
            "IC95_Wilson": [round(g_lo, 2), round(g_hi, 2)],
        }

    def _lat_stats(key: str) -> dict:
        vals = [
            float(r[key])
            for r in rows
            if r.get(key) not in ("", None) and float(r[key]) > 0
        ]
        if not vals:
            return {"mean_ms": 0.0, "sd_ms": 0.0, "p95_ms": 0.0, "max_ms": 0.0, "n": 0}
        return {
            "mean_ms": round(statistics.mean(vals), 2),
            "sd_ms": round(statistics.stdev(vals), 2) if len(vals) > 1 else 0.0,
            "p95_ms": round(float(np.percentile(vals, 95)), 2),
            "max_ms": round(max(vals), 2),
            "n": len(vals),
        }

    return {
        "cenario": scenario_key,
        "cenario_nome": SCENARIOS[scenario_key]["name"],
        "operador": operator,
        "parametros": {
            "threshold_tau": threshold,
            "min_confidence": min_confidence,
            "confirmation_frames": confirmation_frames,
        },
        "total_tentativas": total,
        "total_acertos": correct,
        "total_erros": total - correct,
        "tpr_global_pct": round(tpr_global, 2),
        "ic95_wilson_global": [round(ci_lo, 2), round(ci_hi, 2)],
        "fpr_fechado_medio_pct": round(statistics.mean(fpr_list), 2) if fpr_list else 0.0,
        "latencia_inferencia": _lat_stats("tempo_inferencia_ms"),
        "latencia_classificacao": _lat_stats("tempo_classificacao_ms"),
        "latencia_pipeline_quadro": _lat_stats("tempo_pipeline_ms"),
        "latencia_acionamento_confirmado": _lat_stats("tempo_acionamento_ms"),
        "por_gesto": per_gesture,
        "matriz_confusao": cm,
    }


def _strip_non_bmp_and_dingbats(text: str) -> str:
    """Remove emojis/símbolos ausentes na Segoe UI para evitar quadrados '▯' no Pillow."""
    cleaned = re.sub(r"[\U00010000-\U0010ffff✓✗✔✘⚠📸🎯🎓🏁⏸▶⏹🔄]", "", text or "")
    return re.sub(r"\s{2,}", " ", cleaned).strip()


def render_annotated_bench_frame(
    frame_bgr: np.ndarray,
    scenario_key: str,
    header_title: str,
    header_sub: str,
    expected_label: str = "",
    predicted_label: str = "",
    result_bool: Optional[bool] = None,
    distance_e: Optional[float] = None,
    threshold_tau: float = 0.25,
    confidence: Optional[float] = None,
    inference_ms: float = 0.0,
    trial_idx: int = 0,
    total_trials: int = 0,
) -> Image.Image:
    """
    Desenha legendas nítidas (UTF-8 com acentos) sobre o quadro da câmera usando Pillow,
    incluindo cenário, instrução/resultado (TRUE/FALSE), gesto esperado vs. identificado e latência.
    """
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    base = Image.fromarray(rgb)
    w, h = base.size

    top_h = 64
    bot_h = 74
    canvas = Image.new("RGB", (w, h + top_h + bot_h), (15, 17, 23))
    canvas.paste(base, (0, top_h))

    draw = ImageDraw.Draw(canvas)
    f_bold_lg = _load_pil_font(15, bold=True)
    f_bold_md = _load_pil_font(12, bold=True)
    f_reg_sm = _load_pil_font(12, bold=False)

    scen = SCENARIOS.get(scenario_key, SCENARIOS["A"])

    # Barra superior: Cenário + Instrução/Estado
    draw.rectangle([(0, 0), (w, top_h)], fill=(22, 26, 38))
    draw.line([(0, top_h - 1), (w, top_h - 1)], fill=scen["color"], width=2)

    badge_txt = scen["badge"]
    f_badge = _load_pil_font(11, bold=True)
    tw_b = int(draw.textlength(badge_txt, font=f_badge))
    draw.rounded_rectangle(
        [(10, 8), (24 + tw_b, 30)], radius=5, fill=scen["bg"], outline=scen["color"], width=1
    )
    draw.text((17, 11), badge_txt, font=f_badge, fill=scen["color"])

    if total_trials > 0 and trial_idx > 0:
        idx_txt = f"Teste #{trial_idx:03d} / {total_trials:03d}"
        tw_i = int(draw.textlength(idx_txt, font=f_bold_md))
        draw.text((w - tw_i - 12, 10), idx_txt, font=f_bold_md, fill=(226, 232, 240))

    clean_hdr = _strip_non_bmp_and_dingbats(header_title)[:96]
    hdr_font = f_bold_md if draw.textlength(clean_hdr, font=f_bold_lg) > (w - 24) else f_bold_lg
    draw.text((12, 36), clean_hdr, font=hdr_font, fill=(248, 250, 252))

    # Se houver veredito da tentativa (TRUE / FALSE), desenha selo vetorial no canto do vídeo
    if result_bool is not None:
        is_ok = bool(result_bool)
        pill_bg = (6, 95, 70) if is_ok else (127, 29, 29)
        pill_bd = (16, 185, 129) if is_ok else (239, 68, 68)
        verdict_txt = "CERTO (TRUE)" if is_ok else "ERRADO (FALSE)"
        draw.rounded_rectangle(
            [(12, top_h + 12), (222, top_h + 52)],
            radius=8,
            fill=pill_bg,
            outline=pill_bd,
            width=2,
        )
        # Ícone vetorial nítido (check ou X)
        ix, iy = 26, top_h + 32
        if is_ok:
            draw.line([(ix, iy), (ix + 6, iy + 6), (ix + 16, iy - 7)], fill=(110, 231, 183), width=3)
        else:
            draw.line([(ix, iy - 6), (ix + 13, iy + 7)], fill=(252, 165, 165), width=3)
            draw.line([(ix + 13, iy - 6), (ix, iy + 7)], fill=(252, 165, 165), width=3)
        draw.text((50, top_h + 21), verdict_txt, font=f_bold_lg, fill=(255, 255, 255))

    # Barra inferior: Legenda completa (sem truncar nomes longos em 640px)
    y0 = top_h + h
    if result_bool is True:
        bot_bg = (10, 46, 36)
        bot_bd = (16, 185, 129)
    elif result_bool is False:
        bot_bg = (54, 16, 20)
        bot_bd = (239, 68, 68)
    else:
        bot_bg = (22, 26, 38)
        bot_bd = (45, 51, 72)

    draw.rectangle([(0, y0), (w, y0 + bot_h)], fill=bot_bg)
    draw.line([(0, y0), (w, y0)], fill=bot_bd, width=2)

    if expected_label:
        pred_disp = _strip_non_bmp_and_dingbats(predicted_label) or "—"
        line1 = f"Esperado: {expected_label}   |   Identificado: {pred_disp}"
    else:
        line1 = _strip_non_bmp_and_dingbats(header_sub) or "Pronto para iniciar captura ou bateria de testes."

    dist_str = f"{distance_e:.3f}" if distance_e is not None and math.isfinite(distance_e) else "—"
    conf_str = f"{confidence:.0%}" if confidence is not None else "—"
    res_prefix = (
        "Resultado: TRUE (CERTO)  |  "
        if result_bool is True
        else ("Resultado: FALSE (ERRADO)  |  " if result_bool is False else "")
    )
    line2 = (
        f"{res_prefix}E = {dist_str} (τ = {threshold_tau:.2f})  |  "
        f"Conf: {conf_str}  |  Inferência: {inference_ms:.1f} ms"
    )

    line1_txt = line1[:110]
    line1_font = f_reg_sm if draw.textlength(line1_txt, font=f_bold_md) > (w - 24) else f_bold_md
    draw.text((12, y0 + 12), line1_txt, font=line1_font, fill=(248, 250, 252))
    draw.text((12, y0 + 41), line2[:108], font=f_reg_sm, fill=(203, 213, 225))
    return canvas


class BenchmarkApp(ctk.CTk):
    """Interface dedicada para aprendizado dos 5 gestos e execução guiada do benchmark do TCC."""

    def __init__(self):
        super().__init__()

        self.title("TCC UNIFEI — Interface de Benchmark Experimental (5 Gestos)")
        self.geometry("1540x900")
        self.minsize(1220, 760)
        self.configure(fg_color=COLORS["bg_primary"])

        # Diretórios dedicados do benchmark
        self.bench_dir = DEFAULT_BENCH_DIR
        self._ensure_bench_dirs()

        # Estado de câmera e visão
        self.camera_list: List[tuple] = []
        self.current_camera_index = None
        self.stream: Optional[CameraStream] = None
        self._is_switching_camera = False
        self._reconnect_attempts = 0
        self.flip_h = True
        self.show_landmarks = True

        self.recognizer = HandGestureRecognizer() if MEDIAPIPE_AVAILABLE else None
        self.last_hands: List[dict] = []
        self.last_detail: Optional[dict] = None
        self.last_pipeline_ms: float = 0.0
        self.last_classify_ms: float = 0.0
        self.last_annotated_pil: Optional[Image.Image] = None
        self.fps = 0.0
        self._fps_frames = 0
        self._fps_t0 = time.time()

        # Estado do dicionário de 5 gestos do benchmark
        self.threshold = 0.25
        self.min_confidence = 0.20
        self.confirmation_frames = 3
        self.bench_dict = self._load_or_init_bench_dict()
        self.classifier: Optional[GestureClassifier] = None
        self._rebuild_classifier()

        # Estado de aprendizado (Etapa 1)
        self._learn_active = False
        self._learn_queue: List[int] = []
        self._learn_current_idx: Optional[int] = None
        self._learn_phase = "IDLE"  # IDLE | COUNTDOWN | COLLECT
        self._learn_phase_end = 0.0
        self._learn_samples: List[np.ndarray] = []
        self._learn_handedness: List[str] = []
        self._learn_target_samples = 10

        # Estado da bateria de testes (Etapa 2/3)
        self.scenario_key = "A"
        self._bench_running = False
        self._bench_paused = False
        self._bench_phase = "IDLE"  # IDLE | PREPARE | EVALUATE | FEEDBACK
        self._bench_schedule: List[Dict[str, str]] = []
        self._bench_pos = 0
        self._phase_start_t = 0.0
        self._prep_seconds = 2.0
        self._eval_window_seconds = 2.0
        self._feedback_seconds = 0.90
        self._save_prints = True

        # Acumuladores da tentativa corrente em EVALUATE
        self._eval_first_hand_t: Optional[float] = None
        self._eval_cand_label: Optional[str] = None
        self._eval_streak = 0
        self._eval_best_closest: Optional[dict] = None
        self._eval_best_dist = float("inf")
        self._eval_had_hand = False
        self._last_verdict_overlay: Optional[dict] = None

        # Arquivos e registros da sessão ativa
        self.session_dir: Optional[Path] = None
        self.prints_dir: Optional[Path] = None
        self.csv_path: Optional[Path] = None
        self.session_rows: List[dict] = []

        # Fontes UI
        self.f_title = ctk.CTkFont(family="Segoe UI", size=18, weight="bold")
        self.f_banner = ctk.CTkFont(family="Segoe UI", size=22, weight="bold")
        self.f_sub = ctk.CTkFont(family="Segoe UI", size=13)
        self.f_sec = ctk.CTkFont(family="Segoe UI", size=13, weight="bold")
        self.f_lbl = ctk.CTkFont(family="Segoe UI", size=12)
        self.f_bold = ctk.CTkFont(family="Segoe UI", size=12, weight="bold")
        self.f_small = ctk.CTkFont(family="Segoe UI", size=11)

        # Layout 3 colunas: Sidebar Config/Aprendizado | Vídeo Guiado | Placar/CSV ao vivo
        self.grid_columnconfigure(0, weight=0, minsize=410)
        self.grid_columnconfigure(1, weight=1)
        self.grid_columnconfigure(2, weight=0, minsize=340)
        self.grid_rowconfigure(0, weight=1)

        self._build_sidebar()
        self._build_center_area()
        self._build_right_panel()

        self._refresh_gesture_cards_ui()
        self._on_scenario_change("Cenário A")
        self._update_total_trials_label()

        # Atalhos práticos durante o teste
        self.bind("<space>", self._on_key_space)
        self.bind("<KeyPress-r>", self._on_key_repeat)
        self.bind("<KeyPress-R>", self._on_key_repeat)
        self.bind("<Escape>", self._on_key_escape)

        self.protocol("WM_DELETE_WINDOW", self.on_closing)
        self.scan_cameras_async()
        self.after(30, self._update_loop)

    # ==================================================================
    # Persistência da pasta dedicada e Templates dos 5 gestos
    # ==================================================================
    @property
    def templates_dir(self) -> Path:
        return self.bench_dir / "templates"

    @property
    def sessions_dir(self) -> Path:
        return self.bench_dir / "sessoes"

    @property
    def bench_dict_path(self) -> Path:
        return self.templates_dir / "bench_dictionary.json"

    def _ensure_bench_dirs(self):
        (self.bench_dir / "templates").mkdir(parents=True, exist_ok=True)
        (self.bench_dir / "sessoes").mkdir(parents=True, exist_ok=True)

    def _load_or_init_bench_dict(self) -> dict:
        if self.bench_dict_path.is_file():
            try:
                data = json.loads(self.bench_dict_path.read_text(encoding="utf-8"))
                if isinstance(data, dict) and "gestures" in data:
                    return data
            except Exception as exc:
                print(f"[AVISO] Falha ao ler {self.bench_dict_path}: {exc}")

        return {
            "name": "Benchmark_TCC_5Gestos",
            "threshold": self.threshold,
            "mode": "dinamico",
            "updated_at": "",
            "gestures": [],
        }

    def _save_bench_dict(self):
        self._ensure_bench_dirs()
        self.bench_dict["threshold"] = self.threshold
        self.bench_dict["mode"] = "dinamico"
        self.bench_dict["updated_at"] = datetime.now().isoformat(timespec="seconds")
        self.bench_dict_path.write_text(
            json.dumps(self.bench_dict, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        self._rebuild_classifier()

    def _get_learned_entry(self, code: str) -> Optional[dict]:
        for g in self.bench_dict.get("gestures", []):
            if g.get("gesture_name") == code and g.get("reference_landmarks"):
                return g
        return None

    def _learned_count(self) -> int:
        return sum(1 for g in BENCH_GESTURES if self._get_learned_entry(g["code"]) is not None)

    def _rebuild_classifier(self):
        valid_gestures = [
            g for g in self.bench_dict.get("gestures", []) if g.get("reference_landmarks")
        ]
        if valid_gestures:
            data = {
                "name": "Benchmark_TCC_5Gestos",
                "threshold": self.threshold,
                "mode": "dinamico",
                "gestures": valid_gestures,
            }
            self.classifier = GestureClassifier(data, threshold=self.threshold)
        else:
            self.classifier = None

    # ==================================================================
    # Construção da UI — Coluna Esquerda (Configuração + Aprendizado)
    # ==================================================================
    def _build_sidebar(self):
        outer = ctk.CTkFrame(self, fg_color=COLORS["bg_secondary"], corner_radius=0, width=410)
        outer.grid(row=0, column=0, sticky="nsew")
        outer.grid_propagate(False)
        outer.grid_columnconfigure(0, weight=1)
        outer.grid_rowconfigure(0, weight=1)

        sb = ctk.CTkScrollableFrame(
            outer,
            fg_color="transparent",
            scrollbar_button_color=COLORS["accent_blue"],
            scrollbar_button_hover_color=COLORS["accent_blue_hover"],
        )
        sb.grid(row=0, column=0, sticky="nsew")
        sb.grid_columnconfigure(0, weight=1)
        self._sb = sb

        # Título
        hdr = ctk.CTkFrame(sb, fg_color="transparent")
        hdr.pack(fill="x", padx=14, pady=(14, 8))
        ctk.CTkLabel(
            hdr,
            text="🧪 Benchmark TCC — 5 Gestos",
            font=self.f_title,
            text_color=COLORS["accent_blue"],
        ).pack(anchor="w")
        ctk.CTkLabel(
            hdr,
            text="Aprendizado de templates, cenários A/B/C, prints e CSV",
            font=self.f_small,
            text_color=COLORS["text_muted"],
        ).pack(anchor="w")

        # --- Card 0: Câmera e Pasta Dedicada ---
        card_io = self._make_card(sb)
        row_cam_hdr = ctk.CTkFrame(card_io, fg_color="transparent")
        row_cam_hdr.pack(fill="x", padx=12, pady=(10, 4))
        ctk.CTkLabel(row_cam_hdr, text="📹 Câmera e Pasta do Benchmark", font=self.f_sec).pack(
            side="left"
        )
        self.cam_dot = ctk.CTkLabel(
            row_cam_hdr, text="● Iniciando", font=self.f_small, text_color=COLORS["accent_yellow"]
        )
        self.cam_dot.pack(side="right")

        cam_row = ctk.CTkFrame(card_io, fg_color="transparent")
        cam_row.pack(fill="x", padx=12, pady=(0, 8))
        cam_row.grid_columnconfigure(0, weight=1)
        self.camera_combo = ctk.CTkComboBox(
            cam_row,
            values=["Buscando câmeras..."],
            command=self.on_camera_select,
            font=self.f_lbl,
            height=32,
            fg_color=COLORS["bg_input"],
            border_color=COLORS["border"],
        )
        self.camera_combo.grid(row=0, column=0, sticky="ew")
        self.camera_combo.bind("<Return>", lambda _e: self.on_camera_select(self.camera_combo.get()))
        self.btn_cam_refresh = ctk.CTkButton(
            cam_row,
            text="🔄",
            width=36,
            height=32,
            command=self.scan_cameras_async,
            fg_color=COLORS["bg_input"],
            hover_color=COLORS["accent_blue"],
        )
        self.btn_cam_refresh.grid(row=0, column=1, padx=(6, 0))

        self.btn_cam_ip = ctk.CTkButton(
            cam_row,
            text="📱 IP",
            width=52,
            height=32,
            font=self.f_small,
            command=self._prompt_droidcam_ip,
            fg_color="#334155",
            hover_color=COLORS["accent_blue"],
        )
        self.btn_cam_ip.grid(row=0, column=2, padx=(4, 0))

        dir_row = ctk.CTkFrame(card_io, fg_color="transparent")
        dir_row.pack(fill="x", padx=12, pady=(0, 10))
        dir_row.grid_columnconfigure(0, weight=1)
        self.lbl_bench_dir = ctk.CTkLabel(
            dir_row,
            text=f"📁 {self._short_path(self.bench_dir)}",
            font=self.f_small,
            text_color=COLORS["text_secondary"],
            anchor="w",
        )
        self.lbl_bench_dir.grid(row=0, column=0, sticky="ew")
        ctk.CTkButton(
            dir_row,
            text="Alterar",
            width=64,
            height=26,
            font=self.f_small,
            fg_color="#334155",
            hover_color="#475569",
            command=self._choose_bench_dir,
        ).grid(row=0, column=1, padx=(4, 2))
        ctk.CTkButton(
            dir_row,
            text="Abrir",
            width=56,
            height=26,
            font=self.f_small,
            fg_color="#334155",
            hover_color=COLORS["accent_blue"],
            command=self._open_bench_folder,
        ).grid(row=0, column=2, padx=(2, 0))

        # --- Card 1: Etapa 1 — Aprendizado dos 5 Gestos ---
        card_learn = self._make_card(sb)
        lhdr = ctk.CTkFrame(card_learn, fg_color="transparent")
        lhdr.pack(fill="x", padx=12, pady=(10, 4))
        ctk.CTkLabel(lhdr, text="1. Templates dos 5 Gestos", font=self.f_sec).pack(side="left")
        self.lbl_learn_summary = ctk.CTkLabel(
            lhdr, text="0/5 gravados", font=self.f_small, text_color=COLORS["accent_yellow"]
        )
        self.lbl_learn_summary.pack(side="right")

        ctk.CTkLabel(
            card_learn,
            text="Se já estiverem salvos, reaprender é opcional. Você pode gravar todos em sequência ou recalibrar um gesto isolado:",
            font=self.f_small,
            text_color=COLORS["text_muted"],
            wraplength=355,
            justify="left",
        ).pack(padx=12, pady=(0, 6), anchor="w")

        self.btn_learn_all = ctk.CTkButton(
            card_learn,
            text="🎓 Aprender / Reaprender os 5 Gestos em Sequência",
            height=34,
            font=self.f_bold,
            fg_color=COLORS["accent_purple"],
            hover_color="#7C3AED",
            command=self.start_learn_all,
        )
        self.btn_learn_all.pack(fill="x", padx=12, pady=(0, 8))

        self.gesture_row_widgets: List[dict] = []
        for idx, g in enumerate(BENCH_GESTURES):
            row = ctk.CTkFrame(
                card_learn,
                fg_color=COLORS["bg_input"],
                corner_radius=6,
                border_width=1,
                border_color=COLORS["border"],
            )
            row.pack(fill="x", padx=12, pady=3)
            row.grid_columnconfigure(1, weight=1)

            dot = ctk.CTkLabel(row, text="○", width=22, font=self.f_bold, text_color=COLORS["text_muted"])
            dot.grid(row=0, column=0, padx=(8, 2), pady=6)

            lbl = ctk.CTkLabel(
                row, text=g["label"], font=self.f_lbl, text_color=COLORS["text_primary"], anchor="w"
            )
            lbl.grid(row=0, column=1, sticky="ew", padx=4)

            meta = ctk.CTkLabel(
                row, text="Pendente", font=self.f_small, text_color=COLORS["text_muted"]
            )
            meta.grid(row=0, column=2, padx=6)

            btn = ctk.CTkButton(
                row,
                text="Capturar",
                width=74,
                height=26,
                font=self.f_small,
                fg_color="#334155",
                hover_color=COLORS["accent_blue"],
                command=lambda i=idx: self.start_learn_single(i),
            )
            btn.grid(row=0, column=3, padx=(2, 8), pady=5)

            self.gesture_row_widgets.append({"dot": dot, "lbl": lbl, "meta": meta, "btn": btn})

        ctk.CTkFrame(card_learn, fg_color="transparent", height=6).pack()

        # --- Card 2: Etapa 2 — Cenário Ambiental (A, B ou C) com Legenda ---
        card_scen = self._make_card(sb)
        ctk.CTkLabel(
            card_scen, text="2. Cenário Ambiental de Teste", font=self.f_sec
        ).pack(padx=12, pady=(10, 6), anchor="w")

        self.scen_seg = ctk.CTkSegmentedButton(
            card_scen,
            values=["Cenário A", "Cenário B", "Cenário C"],
            command=self._on_scenario_change,
            font=self.f_bold,
            height=34,
            selected_color=COLORS["accent_blue"],
            selected_hover_color=COLORS["accent_blue_hover"],
        )
        self.scen_seg.set("Cenário A")
        self.scen_seg.pack(fill="x", padx=12, pady=(0, 8))

        self.scen_legend_box = ctk.CTkFrame(
            card_scen,
            fg_color=SCENARIOS["A"]["bg"],
            corner_radius=8,
            border_width=1,
            border_color=SCENARIOS["A"]["color"],
        )
        self.scen_legend_box.pack(fill="x", padx=12, pady=(0, 12))

        self.lbl_scen_title = ctk.CTkLabel(
            self.scen_legend_box,
            text=SCENARIOS["A"]["name"],
            font=self.f_bold,
            text_color=SCENARIOS["A"]["color"],
            anchor="w",
        )
        self.lbl_scen_title.pack(fill="x", padx=10, pady=(8, 2))

        self.lbl_scen_desc = ctk.CTkLabel(
            self.scen_legend_box,
            text=SCENARIOS["A"]["legend"],
            font=self.f_small,
            text_color=COLORS["text_primary"],
            wraplength=338,
            justify="left",
            anchor="w",
        )
        self.lbl_scen_desc.pack(fill="x", padx=10, pady=(0, 8))

        # --- Card 3: Etapa 3 — Parâmetros do Protocolo ---
        card_cfg = self._make_card(sb)
        ctk.CTkLabel(
            card_cfg, text="3. Parâmetros do Experimento", font=self.f_sec
        ).pack(padx=12, pady=(10, 6), anchor="w")

        # Operador + Repetições por gesto
        grid1 = ctk.CTkFrame(card_cfg, fg_color="transparent")
        grid1.pack(fill="x", padx=12, pady=(0, 6))
        grid1.grid_columnconfigure((0, 1), weight=1)

        ctk.CTkLabel(grid1, text="Operador / Voluntário:", font=self.f_small, text_color=COLORS["text_secondary"]).grid(
            row=0, column=0, sticky="w"
        )
        ctk.CTkLabel(grid1, text="Testes por gesto (N):", font=self.f_small, text_color=COLORS["text_secondary"]).grid(
            row=0, column=1, sticky="w", padx=(8, 0)
        )

        self.entry_operator = ctk.CTkEntry(
            grid1, height=30, font=self.f_lbl, fg_color=COLORS["bg_input"], border_color=COLORS["border"]
        )
        self.entry_operator.insert(0, "Autor")
        self.entry_operator.grid(row=1, column=0, sticky="ew", pady=(2, 0))

        self.entry_reps = ctk.CTkEntry(
            grid1, height=30, font=self.f_lbl, fg_color=COLORS["bg_input"], border_color=COLORS["border"]
        )
        self.entry_reps.insert(0, "50")
        self.entry_reps.bind("<KeyRelease>", lambda _e: self._update_total_trials_label())
        self.entry_reps.grid(row=1, column=1, sticky="ew", padx=(8, 0), pady=(2, 0))

        # Botões rápidos de quantidade
        preset_row = ctk.CTkFrame(card_cfg, fg_color="transparent")
        preset_row.pack(fill="x", padx=12, pady=(2, 6))
        self.lbl_total_calc = ctk.CTkLabel(
            preset_row, text="Total: 250 testes", font=self.f_small, text_color=COLORS["accent_blue"]
        )
        self.lbl_total_calc.pack(side="left")
        for val in (50, 25, 10, 5, 2):
            ctk.CTkButton(
                preset_row,
                text=f"{val}x",
                width=36,
                height=22,
                font=self.f_small,
                fg_color="#334155",
                hover_color=COLORS["accent_blue"],
                command=lambda v=val: self._set_reps_preset(v),
            ).pack(side="right", padx=2)

        # Ordem de execução
        ctk.CTkLabel(
            card_cfg, text="Ordem de apresentação dos gestos:", font=self.f_small, text_color=COLORS["text_secondary"]
        ).pack(padx=12, pady=(2, 2), anchor="w")
        self.combo_order = ctk.CTkComboBox(
            card_cfg,
            values=list(ORDER_MODES.keys()),
            font=self.f_lbl,
            height=30,
            fg_color=COLORS["bg_input"],
            border_color=COLORS["border"],
        )
        self.combo_order.set("Alternada (Ciclo 1–5)")
        self.combo_order.pack(fill="x", padx=12, pady=(0, 8))

        # Limiar Tau
        tau_hdr = ctk.CTkFrame(card_cfg, fg_color="transparent")
        tau_hdr.pack(fill="x", padx=12)
        ctk.CTkLabel(
            tau_hdr, text="Limiar de Tolerância (τ):", font=self.f_small, text_color=COLORS["text_secondary"]
        ).pack(side="left")
        self.lbl_tau_val = ctk.CTkLabel(
            tau_hdr, text=f"{self.threshold:.2f}", font=self.f_bold, text_color=COLORS["accent_blue"]
        )
        self.lbl_tau_val.pack(side="right")

        self.slider_tau = ctk.CTkSlider(
            card_cfg,
            from_=0.05,
            to=0.50,
            number_of_steps=45,
            command=self._on_tau_slider,
            progress_color=COLORS["accent_blue"],
        )
        self.slider_tau.set(self.threshold)
        self.slider_tau.pack(fill="x", padx=12, pady=(2, 8))

        # Quadros de confirmação, confiança mínima e tempos
        grid2 = ctk.CTkFrame(card_cfg, fg_color="transparent")
        grid2.pack(fill="x", padx=12, pady=(0, 6))
        grid2.grid_columnconfigure((0, 1, 2), weight=1)

        ctk.CTkLabel(grid2, text="Confirmação (q):", font=self.f_small, text_color=COLORS["text_secondary"]).grid(
            row=0, column=0, sticky="w"
        )
        ctk.CTkLabel(grid2, text="Preparo (s):", font=self.f_small, text_color=COLORS["text_secondary"]).grid(
            row=0, column=1, sticky="w", padx=4
        )
        ctk.CTkLabel(grid2, text="Janela aval. (s):", font=self.f_small, text_color=COLORS["text_secondary"]).grid(
            row=0, column=2, sticky="w"
        )

        self.entry_confirm_frames = ctk.CTkEntry(
            grid2, height=28, font=self.f_lbl, fg_color=COLORS["bg_input"], border_color=COLORS["border"]
        )
        self.entry_confirm_frames.insert(0, "3")
        self.entry_confirm_frames.grid(row=1, column=0, sticky="ew", pady=(2, 0))

        self.entry_prep_s = ctk.CTkEntry(
            grid2, height=28, font=self.f_lbl, fg_color=COLORS["bg_input"], border_color=COLORS["border"]
        )
        self.entry_prep_s.insert(0, "2.0")
        self.entry_prep_s.grid(row=1, column=1, sticky="ew", padx=4, pady=(2, 0))

        self.entry_eval_s = ctk.CTkEntry(
            grid2, height=28, font=self.f_lbl, fg_color=COLORS["bg_input"], border_color=COLORS["border"]
        )
        self.entry_eval_s.insert(0, "2.0")
        self.entry_eval_s.grid(row=1, column=2, sticky="ew", pady=(2, 0))

        self.switch_save_prints = ctk.CTkSwitch(
            card_cfg,
            text="Salvar print PNG (_true / _false) em cada teste",
            font=self.f_small,
            progress_color=COLORS["accent_green"],
        )
        self.switch_save_prints.select()
        self.switch_save_prints.pack(padx=12, pady=(6, 12), anchor="w")

    # ==================================================================
    # Construção da UI — Área Central (Instruções + Vídeo + Controles)
    # ==================================================================
    def _build_center_area(self):
        center = ctk.CTkFrame(self, fg_color=COLORS["bg_primary"], corner_radius=0)
        center.grid(row=0, column=1, sticky="nsew", padx=10, pady=10)
        center.grid_columnconfigure(0, weight=1)
        center.grid_rowconfigure(1, weight=1)

        # Banner superior de instrução guiada
        self.instruction_card = ctk.CTkFrame(
            center,
            fg_color=COLORS["bg_card"],
            corner_radius=12,
            border_width=2,
            border_color=COLORS["border_active"],
        )
        self.instruction_card.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        self.instruction_card.grid_columnconfigure(0, weight=1)

        self.lbl_phase_tag = ctk.CTkLabel(
            self.instruction_card,
            text="PRONTO PARA INICIAR",
            font=self.f_bold,
            text_color=COLORS["accent_blue"],
        )
        self.lbl_phase_tag.grid(row=0, column=0, padx=16, pady=(10, 0), sticky="w")

        self.lbl_counter_top = ctk.CTkLabel(
            self.instruction_card,
            text="FPS: —  |  Inferência: — ms",
            font=self.f_small,
            text_color=COLORS["text_secondary"],
        )
        self.lbl_counter_top.grid(row=0, column=1, padx=16, pady=(10, 0), sticky="e")

        self.lbl_main_prompt = ctk.CTkLabel(
            self.instruction_card,
            text="Verifique os 5 gestos na lateral, escolha o Cenário (A, B ou C) e inicie o teste",
            font=self.f_banner,
            text_color=COLORS["text_primary"],
            anchor="w",
        )
        self.lbl_main_prompt.grid(row=1, column=0, columnspan=2, padx=16, pady=(2, 2), sticky="ew")

        self.lbl_sub_prompt = ctk.CTkLabel(
            self.instruction_card,
            text="Atalhos durante a bateria: [Espaço] Pausar/Retomar   •   [R] Refazer última tentativa   •   [Esc] Encerrar e salvar",
            font=self.f_sub,
            text_color=COLORS["text_secondary"],
            anchor="w",
        )
        self.lbl_sub_prompt.grid(row=2, column=0, columnspan=2, padx=16, pady=(0, 6), sticky="ew")

        self.phase_progress = ctk.CTkProgressBar(
            self.instruction_card, height=8, progress_color=COLORS["accent_blue"]
        )
        self.phase_progress.set(0.0)
        self.phase_progress.grid(row=3, column=0, columnspan=2, padx=16, pady=(0, 10), sticky="ew")

        # Container do vídeo
        self.video_container = ctk.CTkFrame(
            center,
            fg_color="#090B10",
            corner_radius=12,
            border_width=1,
            border_color=COLORS["border"],
        )
        self.video_container.grid(row=1, column=0, sticky="nsew")
        self.video_container.grid_rowconfigure(0, weight=1)
        self.video_container.grid_columnconfigure(0, weight=1)

        self.video_label = ctk.CTkLabel(
            self.video_container,
            text="📷 Conectando à webcam...",
            font=self.f_title,
            text_color=COLORS["text_muted"],
        )
        self.video_label.grid(row=0, column=0, sticky="nsew", padx=6, pady=6)

        # Barra inferior de comando
        ctrl = ctk.CTkFrame(
            center,
            fg_color=COLORS["bg_card"],
            corner_radius=10,
            border_width=1,
            border_color=COLORS["border"],
        )
        ctrl.grid(row=2, column=0, sticky="ew", pady=(8, 0))
        ctrl.grid_columnconfigure(0, weight=2)
        ctrl.grid_columnconfigure((1, 2, 3, 4), weight=0)

        self.btn_start_bench = ctk.CTkButton(
            ctrl,
            text="▶ Iniciar Bateria de Testes",
            height=42,
            font=ctk.CTkFont(family="Segoe UI", size=14, weight="bold"),
            fg_color=COLORS["accent_green"],
            hover_color=COLORS["accent_green_hover"],
            command=self.toggle_start_or_pause_bench,
        )
        self.btn_start_bench.grid(row=0, column=0, padx=10, pady=8, sticky="ew")

        self.btn_repeat_last = ctk.CTkButton(
            ctrl,
            text="↩ Refazer Última [R]",
            height=42,
            width=155,
            font=self.f_bold,
            fg_color="#334155",
            hover_color=COLORS["accent_yellow"],
            state="disabled",
            command=self.repeat_last_trial,
        )
        self.btn_repeat_last.grid(row=0, column=1, padx=4, pady=8)

        self.btn_stop_bench = ctk.CTkButton(
            ctrl,
            text="⏹ Encerrar [Esc]",
            height=42,
            width=135,
            font=self.f_bold,
            fg_color=COLORS["accent_red"],
            hover_color=COLORS["accent_red_hover"],
            state="disabled",
            command=self.stop_benchmark,
        )
        self.btn_stop_bench.grid(row=0, column=2, padx=4, pady=8)

        self.btn_mirror = ctk.CTkButton(
            ctrl,
            text="⇄ Espelho: ON",
            height=42,
            width=118,
            font=self.f_small,
            fg_color=COLORS["accent_blue"],
            command=self._toggle_mirror,
        )
        self.btn_mirror.grid(row=0, column=3, padx=4, pady=8)

        self.btn_skel = ctk.CTkButton(
            ctrl,
            text="✋ Esqueleto: ON",
            height=42,
            width=125,
            font=self.f_small,
            fg_color=COLORS["accent_purple"],
            command=self._toggle_skeleton,
        )
        self.btn_skel.grid(row=0, column=4, padx=(4, 10), pady=8)

    # ==================================================================
    # Construção da UI — Coluna Direita (Placar + Métricas + CSV Log)
    # ==================================================================
    def _build_right_panel(self):
        rp = ctk.CTkFrame(self, fg_color=COLORS["bg_secondary"], corner_radius=0, width=340)
        rp.grid(row=0, column=2, sticky="nsew")
        rp.grid_propagate(False)
        rp.grid_columnconfigure(0, weight=1)
        rp.grid_rowconfigure(3, weight=1)

        ctk.CTkLabel(
            rp, text="📊 Placar e Telemetria da Sessão", font=self.f_sec
        ).grid(row=0, column=0, padx=14, pady=(14, 6), sticky="w")

        # Card Resumo Geral
        stats_card = ctk.CTkFrame(
            rp, fg_color=COLORS["bg_card"], corner_radius=10, border_width=1, border_color=COLORS["border"]
        )
        stats_card.grid(row=1, column=0, padx=12, pady=4, sticky="ew")
        stats_card.grid_columnconfigure((0, 1), weight=1)

        self.lbl_prog_big = ctk.CTkLabel(
            stats_card, text="Progresso: 0 / 0", font=self.f_bold, text_color=COLORS["text_primary"]
        )
        self.lbl_prog_big.grid(row=0, column=0, padx=10, pady=(8, 2), sticky="w")

        self.lbl_tpr_big = ctk.CTkLabel(
            stats_card, text="TPR: —", font=self.f_bold, text_color=COLORS["accent_green"]
        )
        self.lbl_tpr_big.grid(row=0, column=1, padx=10, pady=(8, 2), sticky="e")

        self.overall_progress = ctk.CTkProgressBar(
            stats_card, height=8, progress_color=COLORS["accent_green"]
        )
        self.overall_progress.set(0.0)
        self.overall_progress.grid(row=1, column=0, columnspan=2, padx=10, pady=(2, 6), sticky="ew")

        self.lbl_counts = ctk.CTkLabel(
            stats_card,
            text="✓ True: 0   |   ✗ False: 0   |   Rej: 0",
            font=self.f_small,
            text_color=COLORS["text_secondary"],
        )
        self.lbl_counts.grid(row=2, column=0, columnspan=2, padx=10, pady=(0, 2), sticky="w")

        self.lbl_lat_summary = ctk.CTkLabel(
            stats_card,
            text="Inferência média: — ms  |  Pipeline: — ms",
            font=self.f_small,
            text_color=COLORS["text_muted"],
        )
        self.lbl_lat_summary.grid(row=3, column=0, columnspan=2, padx=10, pady=(0, 8), sticky="w")

        # Card Acertos por Gesto
        per_card = ctk.CTkFrame(
            rp, fg_color=COLORS["bg_card"], corner_radius=10, border_width=1, border_color=COLORS["border"]
        )
        per_card.grid(row=2, column=0, padx=12, pady=6, sticky="ew")
        per_card.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(per_card, text="Taxa de Acerto por Gesto", font=self.f_bold).grid(
            row=0, column=0, columnspan=2, padx=10, pady=(8, 4), sticky="w"
        )
        self.per_gesture_labels: Dict[str, ctk.CTkLabel] = {}
        for i, g in enumerate(BENCH_GESTURES, start=1):
            ctk.CTkLabel(
                per_card, text=g["label"], font=self.f_small, text_color=COLORS["text_secondary"]
            ).grid(row=i, column=0, padx=10, pady=2, sticky="w")
            val_lbl = ctk.CTkLabel(
                per_card, text="0/0 (—)", font=self.f_small, text_color=COLORS["text_muted"]
            )
            val_lbl.grid(row=i, column=1, padx=10, pady=2, sticky="e")
            self.per_gesture_labels[g["label"]] = val_lbl
        ctk.CTkFrame(per_card, fg_color="transparent", height=6).grid(row=6, column=0)

        # Histórico ao vivo do CSV
        log_frame = ctk.CTkFrame(
            rp, fg_color=COLORS["bg_card"], corner_radius=10, border_width=1, border_color=COLORS["border"]
        )
        log_frame.grid(row=3, column=0, padx=12, pady=(2, 8), sticky="nsew")
        log_frame.grid_columnconfigure(0, weight=1)
        log_frame.grid_rowconfigure(1, weight=1)

        ctk.CTkLabel(log_frame, text="Registros Gravados no CSV", font=self.f_bold).grid(
            row=0, column=0, padx=10, pady=(8, 4), sticky="w"
        )
        self.csv_log = ctk.CTkTextbox(
            log_frame,
            font=ctk.CTkFont(family="Consolas", size=11),
            fg_color=COLORS["bg_primary"],
            text_color=COLORS["text_secondary"],
            wrap="none",
        )
        self.csv_log.grid(row=1, column=0, padx=8, pady=(0, 8), sticky="nsew")
        self.csv_log.configure(state="disabled")
        self.csv_log.tag_config("ok", foreground="#34D399")
        self.csv_log.tag_config("err", foreground="#F87171")
        self.csv_log.tag_config("info", foreground="#60A5FA")

        # Botões de exportação / pasta da sessão
        bot_btns = ctk.CTkFrame(rp, fg_color="transparent")
        bot_btns.grid(row=4, column=0, padx=12, pady=(0, 12), sticky="ew")
        bot_btns.grid_columnconfigure((0, 1), weight=1)

        self.btn_open_session = ctk.CTkButton(
            bot_btns,
            text="📂 Abrir Sessão",
            height=32,
            font=self.f_small,
            fg_color="#334155",
            hover_color=COLORS["accent_blue"],
            command=self._open_session_folder,
        )
        self.btn_open_session.grid(row=0, column=0, padx=(0, 4), sticky="ew")

        self.btn_show_summary = ctk.CTkButton(
            bot_btns,
            text="📑 Ver Matriz / IC95%",
            height=32,
            font=self.f_small,
            fg_color="#334155",
            hover_color=COLORS["accent_purple"],
            command=self._show_summary_dialog,
        )
        self.btn_show_summary.grid(row=0, column=1, padx=(4, 0), sticky="ew")

    # ==================================================================
    # Utilitários de UI e Configuração
    # ==================================================================
    def _make_card(self, parent) -> ctk.CTkFrame:
        card = ctk.CTkFrame(
            parent,
            fg_color=COLORS["bg_card"],
            corner_radius=10,
            border_width=1,
            border_color=COLORS["border"],
        )
        card.pack(fill="x", padx=12, pady=5)
        return card

    @staticmethod
    def _short_path(p: Path) -> str:
        s = str(p)
        return s if len(s) <= 36 else "..." + s[-33:]

    def _choose_bench_dir(self):
        if self._bench_running or self._learn_active:
            return
        chosen = filedialog.askdirectory(
            initialdir=str(self.bench_dir), title="Escolher pasta dedicada do Benchmark"
        )
        if chosen:
            self.bench_dir = Path(chosen)
            self._ensure_bench_dirs()
            self.lbl_bench_dir.configure(text=f"📁 {self._short_path(self.bench_dir)}")
            self.bench_dict = self._load_or_init_bench_dict()
            self._rebuild_classifier()
            self._refresh_gesture_cards_ui()

    def _open_bench_folder(self):
        self._ensure_bench_dirs()
        try:
            os.startfile(str(self.bench_dir))
        except Exception as exc:
            messagebox.showinfo("Pasta do Benchmark", f"Caminho:\n{self.bench_dir}\n({exc})")

    def _open_session_folder(self):
        target = self.session_dir if (self.session_dir and self.session_dir.is_dir()) else self.sessions_dir
        try:
            os.startfile(str(target))
        except Exception as exc:
            messagebox.showinfo("Pasta da Sessão", f"Caminho:\n{target}\n({exc})")

    def _on_scenario_change(self, val: str):
        key = val.replace("Cenário ", "").strip()
        if key not in SCENARIOS:
            key = "A"
        self.scenario_key = key
        sc = SCENARIOS[key]
        self.scen_legend_box.configure(fg_color=sc["bg"], border_color=sc["color"])
        self.lbl_scen_title.configure(text=sc["name"], text_color=sc["color"])
        self.lbl_scen_desc.configure(text=sc["legend"])

    def _set_reps_preset(self, val: int):
        if self._bench_running:
            return
        self.entry_reps.delete(0, "end")
        self.entry_reps.insert(0, str(val))
        self._update_total_trials_label()

    def _update_total_trials_label(self):
        try:
            n = max(1, int(self.entry_reps.get().strip()))
        except ValueError:
            n = 50
        self.lbl_total_calc.configure(text=f"Total: {5 * n} testes (5 × {n})")

    def _on_tau_slider(self, val):
        self.threshold = round(float(val), 2)
        self.lbl_tau_val.configure(text=f"{self.threshold:.2f}")
        if self.classifier:
            self.classifier.set_threshold(self.threshold)

    def _toggle_mirror(self):
        self.flip_h = not self.flip_h
        self.btn_mirror.configure(
            text=f"⇄ Espelho: {'ON' if self.flip_h else 'OFF'}",
            fg_color=COLORS["accent_blue"] if self.flip_h else "#334155",
        )

    def _toggle_skeleton(self):
        self.show_landmarks = not self.show_landmarks
        self.btn_skel.configure(
            text=f"✋ Esqueleto: {'ON' if self.show_landmarks else 'OFF'}",
            fg_color=COLORS["accent_purple"] if self.show_landmarks else "#334155",
        )

    def _refresh_gesture_cards_ui(self):
        done = 0
        for idx, g in enumerate(BENCH_GESTURES):
            w = self.gesture_row_widgets[idx]
            entry = self._get_learned_entry(g["code"])
            if entry is not None:
                done += 1
                hand = entry.get("handedness", "")
                hand_pt = {"Right": "Esq", "Left": "Dir"}.get(hand, hand or "OK")
                w["dot"].configure(text="✓", text_color=COLORS["accent_green"])
                w["meta"].configure(text=f"Salvo ({hand_pt})", text_color=COLORS["accent_green"])
                w["btn"].configure(text="Reaprender")
            else:
                w["dot"].configure(text="○", text_color=COLORS["text_muted"])
                w["meta"].configure(text="Pendente", text_color=COLORS["text_muted"])
                w["btn"].configure(text="Capturar")

        if done == len(BENCH_GESTURES):
            self.lbl_learn_summary.configure(
                text="✓ 5/5 prontos", text_color=COLORS["accent_green"]
            )
        else:
            self.lbl_learn_summary.configure(
                text=f"⚠ {done}/5 gravados", text_color=COLORS["accent_yellow"]
            )

    # ==================================================================
    # Gerenciamento de Câmera (suporta USB DirectShow, DroidCam MSMF e URL IP)
    # ==================================================================
    def scan_cameras_async(self):
        self.cam_dot.configure(text="● Buscando...", text_color=COLORS["accent_yellow"])
        self.btn_cam_refresh.configure(state="disabled")
        active_idx = self.current_camera_index

        def _scan():
            found = probe_available_cameras(
                max_index=5,
                active_idx=active_idx,
                active_stream=self.stream,
                timeout=CAMERA_SCAN_TIMEOUT,
            )
            self.after(0, lambda: self._on_scan_done(found))

        threading.Thread(target=_scan, daemon=True).start()

    def _on_scan_done(self, cameras: List[tuple]):
        self.camera_list = cameras
        self.btn_cam_refresh.configure(state="normal")
        if not cameras:
            self.cam_dot.configure(text="● Sem câmera", text_color=COLORS["accent_red"])
            self.camera_combo.configure(values=["Nenhuma câmera encontrada"])
            self.camera_combo.set("Nenhuma câmera encontrada")
            return
        names = [item[1] for item in cameras]
        self.camera_combo.configure(values=names)
        if self.current_camera_index is None:
            default_item = next(
                (item for item in cameras if item[2] == cv2.CAP_DSHOW), cameras[0]
            )
            self.camera_combo.set(default_item[1])
            self.on_camera_select(default_item[1])
        else:
            curr_name = next(
                (item[1] for item in cameras if item[0] == self.current_camera_index), None
            )
            if curr_name:
                self.camera_combo.set(curr_name)

    def _detect_last_droidcam_ip(self) -> str:
        """Lê o último IP usado pelo DroidCam no PC (se existir) para pré-preencher o diálogo."""
        try:
            appdata = os.environ.get("APPDATA", "")
            scene_json = Path(appdata) / "droidcam-obs-client" / "basic" / "scenes" / "Sem nome.json"
            if scene_json.is_file():
                data = json.loads(scene_json.read_text(encoding="utf-8"))
                for src in data.get("sources", []):
                    ip = src.get("settings", {}).get("cur_dev_ip", "")
                    if ip:
                        return f"{ip}:4747"
        except Exception:
            pass
        return "192.168.0.163:4747"

    def _prompt_droidcam_ip(self):
        """Permite conectar direto ao IP/porta do app DroidCam no celular (sem driver virtual)."""
        default_ip = self._detect_last_droidcam_ip()
        dlg = ctk.CTkInputDialog(
            text=(
                "Conexão Wi-Fi direta ao app DroidCam clássico (sem driver virtual):\n"
                "1. Feche o DroidCam Client no PC (File -> Exit) para liberar a porta;\n"
                "2. Informe o IP:Porta exibido no app DroidCam do celular\n"
                f"   (ex: {default_ip}):"
            ),
            title="Conectar DroidCam via IP Direto",
        )
        val = dlg.get_input()
        if val and val.strip():
            raw = val.strip()
            self.camera_combo.set(raw)
            self.on_camera_select(raw)

    def on_camera_select(self, val: str):
        if self._is_switching_camera:
            return
        val_str = (val or "").strip()
        selected_item = next((item for item in self.camera_list if item[1] == val_str), None)
        if selected_item is not None:
            idx, _, pref_be = selected_item
        elif val_str.startswith(("http://", "https://", "rtsp://")) or re.match(
            r"^\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?(?:/.*)?$", val_str
        ):
            idx, pref_be = val_str, None
        else:
            return

        if idx == self.current_camera_index and self.stream is not None:
            return
        self._is_switching_camera = True
        self.cam_dot.configure(text="● Conectando...", text_color=COLORS["accent_yellow"])
        old = self.stream
        self.stream = None
        self.current_camera_index = idx

        def _switch():
            if old is not None:
                old.release()
            ns = CameraStream(idx, preferred_backend=pref_be)
            self.after(0, lambda: self._on_camera_ready(ns))

        threading.Thread(target=_switch, daemon=True).start()

    def _on_camera_ready(self, ns: CameraStream):
        self._is_switching_camera = False
        if ns.is_opened:
            self.stream = ns
            self._reconnect_attempts = 0
            self.cam_dot.configure(text="● Ativa", text_color=COLORS["accent_green"])
            self._fps_frames = 0
            self._fps_t0 = time.time()
        else:
            ns.release()
            self.current_camera_index = None
            self.cam_dot.configure(text="● Erro", text_color=COLORS["accent_red"])

    # ==================================================================
    # Etapa 1 — Aprendizado Guiado dos 5 Gestos de Benchmark
    # ==================================================================
    def start_learn_all(self):
        if self._bench_running:
            messagebox.showwarning("Teste em andamento", "Encerre a bateria atual antes de reaprender.")
            return
        if self.stream is None:
            messagebox.showwarning("Sem câmera", "Conecte uma webcam antes de capturar os gestos.")
            return
        self._learn_queue = list(range(len(BENCH_GESTURES)))
        self._begin_next_learn_item()

    def start_learn_single(self, gesture_idx: int):
        if self._bench_running:
            messagebox.showwarning("Teste em andamento", "Encerre a bateria atual antes de reaprender.")
            return
        if self.stream is None:
            messagebox.showwarning("Sem câmera", "Conecte uma webcam antes de capturar o gesto.")
            return
        self._learn_queue = [gesture_idx]
        self._begin_next_learn_item()

    def _begin_next_learn_item(self):
        if not self._learn_queue:
            self._learn_active = False
            self._learn_phase = "IDLE"
            self._learn_current_idx = None
            self._save_bench_dict()
            self._refresh_gesture_cards_ui()
            self.instruction_card.configure(border_color=COLORS["accent_green"])
            self.lbl_phase_tag.configure(
                text="✓ APRENDIZADO CONCLUÍDO", text_color=COLORS["accent_green"]
            )
            self.lbl_main_prompt.configure(
                text="Templates dos gestos salvos na pasta de benchmark! Pronto para testar."
            )
            self.lbl_sub_prompt.configure(
                text="Escolha o Cenário (A, B ou C) na barra lateral e clique em '▶ Iniciar Bateria de Testes'."
            )
            self.phase_progress.set(1.0)
            return

        self._learn_active = True
        self._learn_current_idx = self._learn_queue.pop(0)
        self._learn_phase = "COUNTDOWN"
        self._learn_phase_end = time.perf_counter() + 3.0
        self._learn_samples = []
        self._learn_handedness = []

        g = BENCH_GESTURES[self._learn_current_idx]
        self.instruction_card.configure(border_color=COLORS["accent_purple"])
        self.lbl_phase_tag.configure(
            text=f"🎓 APRENDENDO GESTO ({self._learn_current_idx + 1}/5)",
            text_color=COLORS["accent_purple"],
        )
        self.lbl_main_prompt.configure(text=f"Posicione e segure: {g['label'].upper()}")
        self.lbl_sub_prompt.configure(text=g["tip"])
        self.phase_progress.configure(progress_color=COLORS["accent_purple"])
        self.phase_progress.set(0.0)

    def _step_learning_state(self, now: float, hands: List[dict]):
        if not self._learn_active or self._learn_current_idx is None:
            return
        g = BENCH_GESTURES[self._learn_current_idx]

        if self._learn_phase == "COUNTDOWN":
            rem = self._learn_phase_end - now
            if rem > 0:
                prog = max(0.0, min(1.0, (3.0 - rem) / 3.0))
                self.phase_progress.set(prog)
                self.lbl_phase_tag.configure(
                    text=f"🎓 PREPARE O GESTO ({self._learn_current_idx + 1}/5) — Capturando em {rem:.1f}s"
                )
            else:
                self._learn_phase = "COLLECT"
                self._learn_phase_end = now + 2.5
                self._learn_samples = []
                self._learn_handedness = []
                self.lbl_phase_tag.configure(
                    text=f"📸 COLETANDO AMOSTRAS: {g['label']} (mantenha a mão firme!)",
                    text_color=COLORS["accent_yellow"],
                )
            return

        if self._learn_phase == "COLLECT":
            if hands:
                h0 = hands[0]
                self._learn_samples.append(h0["normalized_landmarks"].copy())
                self._learn_handedness.append(h0["handedness"])

            n_got = len(self._learn_samples)
            self.phase_progress.set(min(1.0, n_got / self._learn_target_samples))

            if n_got >= self._learn_target_samples or (now >= self._learn_phase_end and n_got >= 4):
                stacked = np.stack(self._learn_samples, axis=0)
                median_lms = np.median(stacked, axis=0).astype(np.float32)
                lms_list = [landmarks_to_list(median_lms)]
                dom_hand = max(set(self._learn_handedness), key=self._learn_handedness.count)

                gest_dir = self.templates_dir / safe_slug(g["short"])
                gest_dir.mkdir(parents=True, exist_ok=True)
                cap_file = gest_dir / "capture_0000.json"
                cap_payload = {
                    "gesture_name": g["code"],
                    "label": g["label"],
                    "handedness": dom_hand,
                    "samples_collected": n_got,
                    "normalized_landmarks": lms_list,
                    "saved_at": datetime.now().isoformat(timespec="seconds"),
                }
                cap_file.write_text(
                    json.dumps(cap_payload, ensure_ascii=False, indent=2), encoding="utf-8"
                )

                # Atualiza ou insere no dicionário de benchmark
                gests = [
                    x
                    for x in self.bench_dict.get("gestures", [])
                    if x.get("gesture_name") != g["code"]
                ]
                gests.append(
                    {
                        "gesture_name": g["code"],
                        "label": g["label"],
                        "handedness": dom_hand,
                        "command_type": "computador",
                        "command": "",
                        "captured_landmarks_path": str(cap_file),
                        "captured_landmarks": lms_list,
                        "reference_landmarks": lms_list,
                    }
                )
                # Mantém na ordem canônica dos 5 gestos
                order_idx = {b["code"]: i for i, b in enumerate(BENCH_GESTURES)}
                gests.sort(key=lambda x: order_idx.get(x["gesture_name"], 99))
                self.bench_dict["gestures"] = gests
                self._save_bench_dict()
                self._refresh_gesture_cards_ui()
                self._append_log(f"[TEMPLATE] ✓ {g['label']} salvo ({n_got} amostras, mediana)\n", "ok")
                self._begin_next_learn_item()

            elif now >= self._learn_phase_end and n_got < 4:
                # Reinicia contagem se a mão não apareceu
                self._learn_phase = "COUNTDOWN"
                self._learn_phase_end = now + 2.5
                self.lbl_phase_tag.configure(
                    text=f"⚠ MÃO NÃO DETECTADA — Reposicione na câmera para '{g['label']}'",
                    text_color=COLORS["accent_red"],
                )

    # ==================================================================
    # Etapa 2 & 3 — Execução Guiada da Bateria Experimental
    # ==================================================================
    def toggle_start_or_pause_bench(self):
        if not self._bench_running:
            self.start_benchmark()
        else:
            self._bench_paused = not self._bench_paused
            if self._bench_paused:
                self.btn_start_bench.configure(
                    text="▶ Retomar Bateria [Espaço]", fg_color=COLORS["accent_green"]
                )
                self.lbl_phase_tag.configure(
                    text="⏸ BATERIA PAUSADA — Pressione Espaço ou clique em Retomar",
                    text_color=COLORS["accent_yellow"],
                )
            else:
                self.btn_start_bench.configure(
                    text="⏸ Pausar [Espaço]", fg_color=COLORS["accent_yellow"]
                )
                if self._bench_phase == "FEEDBACK":
                    self._bench_pos += 1
                self._start_trial_prepare()

    def _read_and_validate_params(self) -> bool:
        if self._learned_count() < len(BENCH_GESTURES):
            missing = [
                g["label"] for g in BENCH_GESTURES if self._get_learned_entry(g["code"]) is None
            ]
            messagebox.showwarning(
                "Templates Incompletos",
                "Capture primeiro os 5 gestos de benchmark antes de iniciar os testes.\n\n"
                f"Faltando: {', '.join(missing)}",
            )
            return False

        if self.stream is None:
            messagebox.showwarning("Sem Câmera", "Nenhuma câmera ativa para realizar os testes.")
            return False

        try:
            reps = int(self.entry_reps.get().strip())
            if reps < 1 or reps > 1000:
                raise ValueError
            self._reps_per_gesture = reps
        except ValueError:
            messagebox.showwarning("Parâmetro Inválido", "Informe uma quantidade inteira de testes por gesto (ex: 50).")
            return False

        try:
            cf = int(self.entry_confirm_frames.get().strip())
            self.confirmation_frames = max(1, min(10, cf))
            self._prep_seconds = max(0.4, min(10.0, float(self.entry_prep_s.get().strip().replace(",", "."))))
            self._eval_window_seconds = max(0.5, min(15.0, float(self.entry_eval_s.get().strip().replace(",", "."))))
        except ValueError:
            messagebox.showwarning("Parâmetro Inválido", "Verifique os campos numéricos de quadros e tempos (s).")
            return False

        self._save_prints = bool(self.switch_save_prints.get() == 1)
        return True

    def start_benchmark(self):
        if self._learn_active:
            messagebox.showwarning("Aprendizado ativo", "Aguarde finalizar a captura dos gestos.")
            return
        if not self._read_and_validate_params():
            return

        self._rebuild_classifier()
        operator = self.entry_operator.get().strip() or "Autor"
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        folder_name = f"Cenario_{self.scenario_key}_{safe_slug(operator)}_{stamp}"

        self.session_dir = self.sessions_dir / folder_name
        self.prints_dir = self.session_dir / "prints"
        self.prints_dir.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.session_dir / f"resultados_Cenario_{self.scenario_key}_{stamp}.csv"

        # Salva cópia exata dos templates usados para reprodutibilidade científica
        (self.session_dir / "templates_usados.json").write_text(
            json.dumps(self.bench_dict, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        # Inicializa CSV com cabeçalho
        with self.csv_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
            writer.writeheader()

        mode_key = ORDER_MODES.get(self.combo_order.get(), "cycle")
        self._bench_schedule = build_trial_schedule(BENCH_GESTURES, self._reps_per_gesture, mode_key)
        self._bench_pos = 0
        self.session_rows = []
        self._bench_running = True
        self._bench_paused = False
        self._last_verdict_overlay = None

        # Limpa log visual e atualiza controles
        self.csv_log.configure(state="normal")
        self.csv_log.delete("1.0", "end")
        self.csv_log.configure(state="disabled")
        self._append_log(
            f"=== Sessão iniciada: {SCENARIOS[self.scenario_key]['name']} | "
            f"τ={self.threshold:.2f} | {len(self._bench_schedule)} testes ===\n",
            "info",
        )

        self.btn_start_bench.configure(
            text="⏸ Pausar [Espaço]", fg_color=COLORS["accent_yellow"], hover_color="#D97706"
        )
        self.btn_stop_bench.configure(state="normal")
        self.btn_repeat_last.configure(state="disabled")
        self._set_config_widgets_state("disabled")
        self._update_scoreboard_ui()

        self._start_trial_prepare()

    def _set_config_widgets_state(self, state: str):
        for w in (
            self.btn_learn_all,
            self.entry_operator,
            self.entry_reps,
            self.combo_order,
            self.entry_confirm_frames,
            self.entry_prep_s,
            self.entry_eval_s,
        ):
            w.configure(state=state)
        for gw in self.gesture_row_widgets:
            gw["btn"].configure(state=state)

    def _start_trial_prepare(self):
        if self._bench_pos >= len(self._bench_schedule):
            self._finish_benchmark_complete()
            return

        self._bench_phase = "PREPARE"
        self._phase_start_t = time.perf_counter()
        self._last_verdict_overlay = None

        target = self._bench_schedule[self._bench_pos]
        total = len(self._bench_schedule)
        idx1 = self._bench_pos + 1

        self.instruction_card.configure(border_color=COLORS["accent_blue"])
        self.lbl_phase_tag.configure(
            text=f"🎯 PRÓXIMO GESTO [{idx1}/{total}] — Prepare a postura...",
            text_color=COLORS["accent_blue"],
        )
        self.lbl_main_prompt.configure(
            text=f"Faça o gesto:  {target['label'].upper()}",
            text_color=COLORS["text_primary"],
        )
        self.lbl_sub_prompt.configure(text=target["tip"])
        self.phase_progress.configure(progress_color=COLORS["accent_blue"])
        self.phase_progress.set(0.0)

    def _start_trial_evaluate(self, now: float):
        self._bench_phase = "EVALUATE"
        self._phase_start_t = now
        self._eval_first_hand_t = None
        self._eval_cand_label = None
        self._eval_streak = 0
        self._eval_best_closest = None
        self._eval_best_dist = float("inf")
        self._eval_had_hand = False

        target = self._bench_schedule[self._bench_pos]
        idx1 = self._bench_pos + 1
        total = len(self._bench_schedule)
        self.instruction_card.configure(border_color=COLORS["accent_yellow"])
        self.lbl_phase_tag.configure(
            text=f"📸 AVALIANDO [{idx1}/{total}] — Mantenha a postura firme!",
            text_color=COLORS["accent_yellow"],
        )
        self.lbl_main_prompt.configure(text=f"Avaliando:  {target['label'].upper()}")
        self.phase_progress.configure(progress_color=COLORS["accent_yellow"])
        self.phase_progress.set(0.0)

    def _step_benchmark_state(
        self,
        now: float,
        hands: List[dict],
        detail: Optional[dict],
        infer_ms: float,
        classify_ms: float,
        pipeline_ms: float,
    ):
        if not self._bench_running or self._bench_paused:
            return

        if self._bench_phase == "PREPARE":
            elapsed = now - self._phase_start_t
            rem = self._prep_seconds - elapsed
            if rem > 0:
                self.phase_progress.set(min(1.0, elapsed / self._prep_seconds))
                idx1 = self._bench_pos + 1
                total = len(self._bench_schedule)
                self.lbl_phase_tag.configure(
                    text=f"🎯 PREPARE O GESTO [{idx1}/{total}] — Avaliando em {rem:.1f}s"
                )
            else:
                self._start_trial_evaluate(now)
            return

        if self._bench_phase == "EVALUATE":
            elapsed = now - self._phase_start_t
            self.phase_progress.set(min(1.0, elapsed / self._eval_window_seconds))

            if hands:
                self._eval_had_hand = True
                if self._eval_first_hand_t is None:
                    self._eval_first_hand_t = now

                if detail:
                    dist = float(detail.get("best_distance", float("inf")))
                    if dist < self._eval_best_dist:
                        self._eval_best_dist = dist
                        self._eval_best_closest = detail.get("closest")

                    match = detail.get("match")
                    if match and match.get("confidence", 0.0) >= self.min_confidence:
                        lbl = match["label"]
                        if lbl == self._eval_cand_label:
                            self._eval_streak += 1
                        else:
                            self._eval_cand_label = lbl
                            self._eval_streak = 1

                        if self._eval_streak >= self.confirmation_frames:
                            actuation_ms = (
                                (now - self._eval_first_hand_t) * 1000.0
                                if self._eval_first_hand_t is not None
                                else pipeline_ms
                            )
                            self._record_trial_outcome(
                                predicted_label=lbl,
                                distance_e=float(match["distance"]),
                                confidence=float(match["confidence"]),
                                infer_ms=infer_ms,
                                classify_ms=classify_ms,
                                pipeline_ms=pipeline_ms,
                                actuation_ms=actuation_ms,
                            )
                            return
                    else:
                        self._eval_cand_label = None
                        self._eval_streak = 0
            else:
                self._eval_cand_label = None
                self._eval_streak = 0

            # Fim da janela máxima de avaliação sem confirmação -> REJEITADO / SEM_MAO
            if elapsed >= self._eval_window_seconds:
                rej_label = "REJEITADO" if self._eval_had_hand else "SEM_MAO"
                best_conf = (
                    float(self._eval_best_closest.get("confidence", 0.0))
                    if self._eval_best_closest
                    else 0.0
                )
                self._record_trial_outcome(
                    predicted_label=rej_label,
                    distance_e=self._eval_best_dist,
                    confidence=best_conf,
                    infer_ms=infer_ms,
                    classify_ms=classify_ms,
                    pipeline_ms=pipeline_ms,
                    actuation_ms=elapsed * 1000.0,
                )
            return

        if self._bench_phase == "FEEDBACK":
            if (now - self._phase_start_t) >= self._feedback_seconds:
                self._bench_pos += 1
                self._start_trial_prepare()

    def _record_trial_outcome(
        self,
        predicted_label: str,
        distance_e: float,
        confidence: float,
        infer_ms: float,
        classify_ms: float,
        pipeline_ms: float,
        actuation_ms: float,
    ):
        target = self._bench_schedule[self._bench_pos]
        expected_label = target["label"]
        is_correct = predicted_label == expected_label
        res_str = "true" if is_correct else "false"
        idx1 = self._bench_pos + 1
        total = len(self._bench_schedule)

        # Atualiza imediatamente a UI e o overlay de vídeo com o veredito antes do print!
        self._last_verdict_overlay = {
            "expected": expected_label,
            "predicted": predicted_label,
            "result_bool": is_correct,
            "distance_e": distance_e,
            "confidence": confidence,
            "infer_ms": infer_ms,
            "idx1": idx1,
            "total": total,
        }

        if is_correct:
            self.instruction_card.configure(border_color=COLORS["accent_green"])
            self.lbl_phase_tag.configure(
                text=f"✓ TENTATIVA #{idx1}/{total} — RESULTADO: TRUE (ACERTOU)",
                text_color=COLORS["accent_green"],
            )
            self.lbl_main_prompt.configure(
                text=f"✓ Identificado: {predicted_label}  (E = {distance_e:.3f} | {infer_ms:.1f} ms)",
                text_color=COLORS["accent_green"],
            )
            self.phase_progress.configure(progress_color=COLORS["accent_green"])
        else:
            self.instruction_card.configure(border_color=COLORS["accent_red"])
            self.lbl_phase_tag.configure(
                text=f"✗ TENTATIVA #{idx1}/{total} — RESULTADO: FALSE (ERROU)",
                text_color=COLORS["accent_red"],
            )
            dist_txt = f"{distance_e:.3f}" if math.isfinite(distance_e) else "—"
            self.lbl_main_prompt.configure(
                text=f"✗ Esperado: {expected_label}  →  Identificado: {predicted_label} (E = {dist_txt})",
                text_color=COLORS["accent_red"],
            )
            self.phase_progress.configure(progress_color=COLORS["accent_red"])

        self.phase_progress.set(1.0)

        # Renderiza o quadro atual com a legenda completa do resultado antes de capturar o print
        if hasattr(self, "_latest_drawn_bgr") and self._latest_drawn_bgr is not None:
            self._render_to_video_widget(self._latest_drawn_bgr, infer_ms)

        print_rel_name = ""
        if self._save_prints and self.prints_dir is not None:
            fname = (
                f"{idx1:03d}_Cen{self.scenario_key}_"
                f"esp-{safe_slug(target['short'])}_"
                f"id-{safe_slug(predicted_label)}_{res_str}.png"
            )
            out_png = self.prints_dir / fname
            self._save_interface_screenshot(out_png)
            print_rel_name = f"prints/{fname}"

        operator = self.entry_operator.get().strip() or "Autor"
        row = {
            "index": idx1,
            "cenario": self.scenario_key,
            "operador": operator,
            "gesto_esperado": expected_label,
            "gesto_identificado": predicted_label,
            "resultado": res_str,
            "tempo_inferencia_ms": round(infer_ms, 2),
            "tempo_classificacao_ms": round(classify_ms, 3),
            "tempo_pipeline_ms": round(pipeline_ms, 2),
            "tempo_acionamento_ms": round(actuation_ms, 2),
            "distancia_e": round(distance_e, 4) if math.isfinite(distance_e) else "",
            "confianca": round(confidence, 4),
            "limiar_tau": round(self.threshold, 2),
            "quadros_confirmacao": self.confirmation_frames,
            "arquivo_print": print_rel_name,
            "timestamp": datetime.now().isoformat(timespec="milliseconds"),
        }
        self.session_rows.append(row)
        self._flush_csv_and_summaries()

        self.btn_repeat_last.configure(state="normal")
        self._update_scoreboard_ui()
        self._append_log(
            f"#{idx1:03d} | {expected_label[:16]:<16} -> {predicted_label[:16]:<16} | "
            f"{res_str.upper():<5} | {infer_ms:5.1f}ms\n",
            "ok" if is_correct else "err",
        )

        self._bench_phase = "FEEDBACK"
        self._phase_start_t = time.perf_counter()

    def _save_interface_screenshot(self, out_path: Path):
        """
        Captura print da janela completa da interface com legenda e resultado (TRUE/FALSE).
        Caso o sistema operacional bloqueie screen grab (ex: tela bloqueada/headless),
        salva automaticamente o painel composto de alta definição com o quadro anotado e legendas.
        """
        self.update_idletasks()
        try:
            if self.state() != "iconic":
                hwnd = self.winfo_id()
                rect = wintypes.RECT()
                # Busca a janela raiz (top-level HWND) para capturar toda a interface
                root_hwnd = ctypes.windll.user32.GetAncestor(hwnd, 2) or hwnd
                if ctypes.windll.user32.GetWindowRect(root_hwnd, ctypes.byref(rect)):
                    bbox = (rect.left, rect.top, rect.right, rect.bottom)
                    if (bbox[2] - bbox[0]) > 200 and (bbox[3] - bbox[1]) > 200:
                        grabbed = ImageGrab.grab(bbox=bbox, all_screens=True)
                        arr = np.asarray(grabbed)
                        if arr.size > 0 and float(arr.std()) > 3.0:
                            grabbed.save(out_path, format="PNG")
                            return
        except Exception:
            pass

        # Fallback garantido: salva o quadro completo renderizado com cabeçalho, cenário e legenda
        if self.last_annotated_pil is not None:
            self.last_annotated_pil.save(out_path, format="PNG")

    def repeat_last_trial(self):
        """Desfaz a última tentativa registrada (remove linha do CSV e apaga print) e repete."""
        if not self._bench_running or not self.session_rows:
            return
        removed = self.session_rows.pop()
        rel_png = removed.get("arquivo_print", "")
        if rel_png and self.session_dir is not None:
            p = self.session_dir / rel_png
            if p.is_file():
                try:
                    p.unlink()
                except Exception:
                    pass

        self._bench_pos = max(0, int(removed["index"]) - 1)
        self._rewrite_csv_from_rows()
        self._flush_csv_and_summaries(append_last=False)
        self._update_scoreboard_ui()
        self._append_log(f"[REFAZER] Tentativa #{removed['index']:03d} descartada — repetindo...\n", "info")
        if not self.session_rows:
            self.btn_repeat_last.configure(state="disabled")
        self._bench_paused = False
        self.btn_start_bench.configure(text="⏸ Pausar [Espaço]", fg_color=COLORS["accent_yellow"])
        self._start_trial_prepare()

    def _rewrite_csv_from_rows(self):
        if self.csv_path is None:
            return
        with self.csv_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
            writer.writeheader()
            writer.writerows(self.session_rows)

    def _flush_csv_and_summaries(self, append_last: bool = True):
        if self.csv_path is None or self.session_dir is None:
            return
        if append_last and self.session_rows:
            with self.csv_path.open("a", encoding="utf-8", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
                writer.writerow(self.session_rows[-1])

        summary = compute_session_summary(
            self.session_rows,
            scenario_key=self.scenario_key,
            operator=self.entry_operator.get().strip() or "Autor",
            threshold=self.threshold,
            min_confidence=self.min_confidence,
            confirmation_frames=self.confirmation_frames,
        )
        (self.session_dir / "resumo_estatistico.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        # Salva matriz de confusão pronta para as Tabelas 4.2 e 4.3 da Monografia
        cm_path = self.session_dir / "matriz_confusao.csv"
        labels = [g["label"] for g in BENCH_GESTURES]
        cols = labels + ["REJEITADO", "TP", "FP", "TN", "TPR_%", "FPR_fechado_%"]
        with cm_path.open("w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["Classe Real \\ Predita"] + cols)
            for lbl in labels:
                pg = summary["por_gesto"][lbl]
                row_vals = [summary["matriz_confusao"][lbl][c] for c in labels + ["REJEITADO"]]
                row_vals += [pg["TP"], pg["FP"], pg["TN"], pg["TPR_pct"], pg["FPR_fechado_pct"]]
                w.writerow([lbl] + row_vals)

        (self.session_dir / "resumo_estatistico.txt").write_text(
            self._format_summary_text(summary), encoding="utf-8"
        )

    def stop_benchmark(self):
        if not self._bench_running:
            return
        self._bench_running = False
        self._bench_paused = False
        self._bench_phase = "IDLE"
        self._set_config_widgets_state("normal")
        self.btn_start_bench.configure(
            text="▶ Iniciar Bateria de Testes",
            fg_color=COLORS["accent_green"],
            hover_color=COLORS["accent_green_hover"],
        )
        self.btn_stop_bench.configure(state="disabled")
        self.btn_repeat_last.configure(state="disabled")
        self._flush_csv_and_summaries(append_last=False)

        n_done = len(self.session_rows)
        self.instruction_card.configure(border_color=COLORS["border_active"])
        self.lbl_phase_tag.configure(
            text=f"⏹ SESSÃO ENCERRADA ({n_done} tentativas salvas)", text_color=COLORS["accent_blue"]
        )
        self.lbl_main_prompt.configure(
            text=f"Resultados e prints salvos em: {self.session_dir.name if self.session_dir else ''}",
            text_color=COLORS["text_primary"],
        )
        self._append_log(f"=== Sessão encerrada ({n_done} registros salvos) ===\n", "info")

    def _finish_benchmark_complete(self):
        self._bench_running = False
        self._bench_paused = False
        self._bench_phase = "IDLE"
        self._set_config_widgets_state("normal")
        self.btn_start_bench.configure(
            text="▶ Iniciar Nova Bateria",
            fg_color=COLORS["accent_green"],
            hover_color=COLORS["accent_green_hover"],
        )
        self.btn_stop_bench.configure(state="disabled")
        self.btn_repeat_last.configure(state="disabled")

        summary = compute_session_summary(
            self.session_rows,
            scenario_key=self.scenario_key,
            operator=self.entry_operator.get().strip() or "Autor",
            threshold=self.threshold,
            min_confidence=self.min_confidence,
            confirmation_frames=self.confirmation_frames,
        )
        lo, hi = summary["ic95_wilson_global"]
        self.instruction_card.configure(border_color=COLORS["accent_green"])
        self.lbl_phase_tag.configure(
            text=f"🏁 BATERIA CONCLUÍDA — {SCENARIOS[self.scenario_key]['badge']}",
            text_color=COLORS["accent_green"],
        )
        self.lbl_main_prompt.configure(
            text=f"TPR Global: {summary['tpr_global_pct']:.1f}% (IC 95%: [{lo:.1f}%; {hi:.1f}%])  |  "
            f"Inferência: {summary['latencia_inferencia']['mean_ms']:.1f} ms",
            text_color=COLORS["accent_green"],
        )
        self.lbl_sub_prompt.configure(
            text=f"CSV e prints salvos em: {self.session_dir}",
        )
        self._append_log("=== BATERIA 100% CONCLUÍDA! ===\n", "ok")
        self._show_summary_dialog()

    # ==================================================================
    # Atualização do Placar, Relatório e Loop Principal de Vídeo
    # ==================================================================
    def _update_scoreboard_ui(self):
        total_planned = len(self._bench_schedule) if self._bench_schedule else 0
        done = len(self.session_rows)
        trues = sum(1 for r in self.session_rows if r["resultado"] == "true")
        falses = done - trues
        rejs = sum(
            1
            for r in self.session_rows
            if r["gesto_identificado"] in ("REJEITADO", "SEM_MAO")
        )
        tpr = (trues / done * 100.0) if done > 0 else 0.0

        self.lbl_prog_big.configure(text=f"Progresso: {done} / {total_planned}")
        self.lbl_tpr_big.configure(text=f"TPR: {tpr:.1f}%" if done > 0 else "TPR: —")
        self.overall_progress.set((done / total_planned) if total_planned > 0 else 0.0)
        self.lbl_counts.configure(
            text=f"✓ True: {trues}   |   ✗ False: {falses}   |   Rej: {rejs}"
        )

        if done > 0:
            inf_m = statistics.mean(float(r["tempo_inferencia_ms"]) for r in self.session_rows)
            pip_m = statistics.mean(float(r["tempo_pipeline_ms"]) for r in self.session_rows)
            self.lbl_lat_summary.configure(
                text=f"Inferência média: {inf_m:.1f} ms  |  Pipeline: {pip_m:.1f} ms"
            )
        else:
            self.lbl_lat_summary.configure(text="Inferência média: — ms  |  Pipeline: — ms")

        for g in BENCH_GESTURES:
            lbl = g["label"]
            sub = [r for r in self.session_rows if r["gesto_esperado"] == lbl]
            k = sum(1 for r in sub if r["resultado"] == "true")
            n = len(sub)
            pct = f"{(k / n * 100.0):.0f}%" if n > 0 else "—"
            col = (
                COLORS["accent_green"]
                if (n > 0 and k / n >= 0.95)
                else (COLORS["accent_yellow"] if n > 0 else COLORS["text_muted"])
            )
            self.per_gesture_labels[lbl].configure(text=f"{k}/{n} ({pct})", text_color=col)

    def _append_log(self, msg: str, tag: str = "info"):
        self.csv_log.configure(state="normal")
        self.csv_log.insert("end", msg, tag)
        self.csv_log.see("end")
        self.csv_log.configure(state="disabled")

    def _format_summary_text(self, summary: dict) -> str:
        lo, hi = summary["ic95_wilson_global"]
        inf = summary["latencia_inferencia"]
        pip = summary["latencia_pipeline_quadro"]
        act = summary["latencia_acionamento_confirmado"]
        lines = [
            f"RESUMO DO BENCHMARK — {summary['cenario_nome']}",
            f"Operador: {summary['operador']}  |  Limiar τ = {summary['parametros']['threshold_tau']:.2f}  |  "
            f"Confirmação: {summary['parametros']['confirmation_frames']} quadros",
            "-" * 74,
            f"Tentativas: {summary['total_tentativas']}  |  Acertos (true): {summary['total_acertos']}  |  "
            f"Erros (false): {summary['total_erros']}",
            f"TPR Global: {summary['tpr_global_pct']:.2f}%   |   IC 95% (Wilson): [{lo:.2f}%; {hi:.2f}%]",
            f"FPR Médio (conjunto fechado): {summary['fpr_fechado_medio_pct']:.2f}%",
            f"Latência Inferência MediaPipe : média {inf['mean_ms']:.2f} ms | DP {inf['sd_ms']:.2f} ms | p95 {inf['p95_ms']:.2f} ms",
            f"Latência Pipeline por Quadro  : média {pip['mean_ms']:.2f} ms | DP {pip['sd_ms']:.2f} ms | p95 {pip['p95_ms']:.2f} ms",
            f"Latência Acionamento (c/ {summary['parametros']['confirmation_frames']}q): média {act['mean_ms']:.2f} ms | DP {act['sd_ms']:.2f} ms | p95 {act['p95_ms']:.2f} ms",
            "-" * 74,
            "DESEMPENHO POR GESTO:",
        ]
        for lbl, pg in summary["por_gesto"].items():
            glo, ghi = pg["IC95_Wilson"]
            lines.append(
                f"  • {lbl:<25} | TP={pg['TP']:>3}/{pg['N']:<3} | TPR={pg['TPR_pct']:>6.2f}% "
                f"[{glo:>5.1f}%; {ghi:>5.1f}%] | FP={pg['FP']:>2} | Rej={pg['REJEITADO']:>2} | FPR={pg['FPR_fechado_pct']:.2f}%"
            )
        lines.append("-" * 74)
        if self.csv_path:
            lines.append(f"CSV: {self.csv_path}")
        return "\n".join(lines)

    def _show_summary_dialog(self):
        if not self.session_rows:
            messagebox.showinfo("Sem Dados", "Nenhuma tentativa registrada na sessão atual ainda.")
            return
        summary = compute_session_summary(
            self.session_rows,
            scenario_key=self.scenario_key,
            operator=self.entry_operator.get().strip() or "Autor",
            threshold=self.threshold,
            min_confidence=self.min_confidence,
            confirmation_frames=self.confirmation_frames,
        )
        win = ctk.CTkToplevel(self)
        win.title("Resumo Estatístico e Matriz de Confusão (Pronto para a Monografia)")
        win.geometry("780x500")
        win.transient(self)

        box = ctk.CTkTextbox(win, font=ctk.CTkFont(family="Consolas", size=12), wrap="none")
        box.pack(fill="both", expand=True, padx=14, pady=14)
        box.insert("1.0", self._format_summary_text(summary))
        box.configure(state="disabled")

    def _render_to_video_widget(self, drawn_bgr: np.ndarray, infer_ms: float):
        """Gera a imagem anotada com cabeçalho/rodapé e atualiza o widget central de vídeo."""
        exp_lbl = ""
        pred_lbl = ""
        res_bool: Optional[bool] = None
        dist_e: Optional[float] = None
        conf_v: Optional[float] = None
        idx1 = 0
        total = len(self._bench_schedule) if self._bench_running else 0
        hdr_title = self.lbl_main_prompt.cget("text")
        hdr_sub = self.lbl_sub_prompt.cget("text")

        if self._bench_running and self._bench_phase == "FEEDBACK" and self._last_verdict_overlay:
            ov = self._last_verdict_overlay
            exp_lbl = ov["expected"]
            pred_lbl = ov["predicted"]
            res_bool = ov["result_bool"]
            dist_e = ov["distance_e"]
            conf_v = ov["confidence"]
            idx1 = ov["idx1"]
            total = ov["total"]
        elif self._bench_running and self._bench_pos < len(self._bench_schedule):
            exp_lbl = self._bench_schedule[self._bench_pos]["label"]
            idx1 = self._bench_pos + 1
            if self.last_detail and self.last_detail.get("match"):
                m = self.last_detail["match"]
                pred_lbl = m["label"]
                dist_e = m["distance"]
                conf_v = m["confidence"]
            elif self.last_detail and self.last_detail.get("closest"):
                c = self.last_detail["closest"]
                pred_lbl = f"próx: {c['label']} (>τ)"
                dist_e = self.last_detail["best_distance"]
                conf_v = c.get("confidence", 0.0)
            else:
                pred_lbl = "Aguardando mão..."
        elif self.last_detail and self.last_detail.get("match"):
            m = self.last_detail["match"]
            hdr_sub = f"Preview ao vivo: reconhecido '{m['label']}' ({m['confidence']:.0%})"
            dist_e = m["distance"]
            conf_v = m["confidence"]
        elif self.last_detail and self.last_detail.get("closest"):
            dist_e = self.last_detail["best_distance"]

        annotated_pil = render_annotated_bench_frame(
            frame_bgr=drawn_bgr,
            scenario_key=self.scenario_key,
            header_title=hdr_title,
            header_sub=hdr_sub,
            expected_label=exp_lbl,
            predicted_label=pred_lbl,
            result_bool=res_bool,
            distance_e=dist_e,
            threshold_tau=self.threshold,
            confidence=conf_v,
            inference_ms=infer_ms,
            trial_idx=idx1,
            total_trials=total,
        )
        self.last_annotated_pil = annotated_pil

        cw = max(240, self.video_container.winfo_width() - 16)
        ch = max(200, self.video_container.winfo_height() - 16)
        iw, ih = annotated_pil.size
        scale = min(cw / iw, ch / ih)
        nw, nh = max(1, int(iw * scale)), max(1, int(ih * scale))
        disp = annotated_pil.resize((nw, nh), Image.Resampling.BILINEAR)
        ctk_img = ctk.CTkImage(light_image=disp, dark_image=disp, size=(nw, nh))
        self.video_label.configure(image=ctk_img, text="")
        self._photo_ref = ctk_img

    def _update_loop(self):
        stream = self.stream
        if stream is not None:
            if stream.is_dead:
                self.stream = None
                threading.Thread(target=stream.release, daemon=True).start()
                if self._reconnect_attempts < 3 and self.current_camera_index is not None:
                    self._reconnect_attempts += 1
                    cam_idx = self.current_camera_index
                    cam_name = next((item[1] for item in self.camera_list if item[0] == cam_idx), None)
                    self.current_camera_index = None
                    if cam_name:
                        self.after(CAMERA_RECONNECT_DELAY, lambda: self.on_camera_select(cam_name))
            else:
                t_p0 = time.perf_counter()
                ret, frame = stream.read()
                if ret and frame is not None:
                    if self.flip_h:
                        frame = cv2.flip(frame, 1)

                    infer_ms = 0.0
                    classify_ms = 0.0
                    hands: List[dict] = []
                    detail: Optional[dict] = None

                    if self.recognizer is not None:
                        self.recognizer.process_frame(frame, invert_handedness=not self.flip_h)
                        infer_ms = self.recognizer.last_inference_ms
                        hands = self.recognizer.get_all_hands_info()

                        if hands and self.classifier is not None:
                            tc0 = time.perf_counter()
                            detail = self.classifier.classify_detailed(
                                hands, min_confidence=self.min_confidence
                            )
                            classify_ms = (time.perf_counter() - tc0) * 1000.0

                        if self.show_landmarks:
                            match_draw = detail.get("match") if detail else None
                            self.recognizer.draw_landmarks(frame, recognition_match=match_draw)

                    pipeline_ms = (time.perf_counter() - t_p0) * 1000.0
                    self.last_hands = hands
                    self.last_detail = detail
                    self.last_pipeline_ms = pipeline_ms
                    self.last_classify_ms = classify_ms
                    self._latest_drawn_bgr = frame

                    now_pc = time.perf_counter()
                    if self._learn_active:
                        self._step_learning_state(now_pc, hands)
                    elif self._bench_running:
                        self._step_benchmark_state(
                            now_pc, hands, detail, infer_ms, classify_ms, pipeline_ms
                        )

                    self._render_to_video_widget(frame, infer_ms)

                    self._fps_frames += 1
                    now_wall = time.time()
                    if (now_wall - self._fps_t0) >= 1.0:
                        self.fps = self._fps_frames / (now_wall - self._fps_t0)
                        self._fps_frames = 0
                        self._fps_t0 = now_wall
                    self.lbl_counter_top.configure(
                        text=f"FPS: {self.fps:.0f}  |  Inferência: {infer_ms:.1f} ms  |  Pipeline: {pipeline_ms:.1f} ms"
                    )

        self.after(30, self._update_loop)

    # ==================================================================
    # Atalhos de Teclado e Encerramento
    # ==================================================================
    def _is_typing_in_entry(self) -> bool:
        focused = self.focus_get()
        return focused is not None and "entry" in str(type(focused)).lower()

    def _on_key_space(self, _event):
        if self._bench_running and not self._is_typing_in_entry():
            self.toggle_start_or_pause_bench()

    def _on_key_repeat(self, _event):
        if self._bench_running and not self._is_typing_in_entry():
            self.repeat_last_trial()

    def _on_key_escape(self, _event):
        if self._bench_running:
            self.stop_benchmark()
        elif self._learn_active:
            self._learn_active = False
            self._learn_queue = []
            self.lbl_phase_tag.configure(text="APRENDIZADO CANCELADO", text_color=COLORS["accent_yellow"])

    def on_closing(self):
        if self._bench_running:
            self._flush_csv_and_summaries(append_last=False)
        self._bench_running = False
        self._learn_active = False
        if self.stream is not None:
            self.stream.release()
            self.stream = None
        if self.recognizer is not None:
            self.recognizer.release()
        self.destroy()


if __name__ == "__main__":
    app = BenchmarkApp()
    app.mainloop()
