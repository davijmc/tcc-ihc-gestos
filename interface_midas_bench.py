#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
interface_midas_bench.py — Plataforma Guiada de Benchmark Anti-Midas Touch (TCC UNIFEI)

Avaliação experimental em Conjunto Aberto (Open-Set) da estabilidade temporal e da
mitigação de acionamentos involuntários (efeito Midas Touch — Seção 4.3 da Monografia),
mantendo exatamente o mesmo padrão visual e arquitetural de `interface_bench.py`:

1. Compartilha os templates dos 5 gestos em `benchmark_tcc/templates/bench_dictionary.json`
   (permitindo aprender/recalibrar todos ou gestos isolados caso troque de câmera).
2. Guia o operador em tempo real por um protocolo estruturado de atividades cotidianas
   não intencionais (Conversação livre gesticulando, Digitação/Mouse, Movimentos
   cotidianos incidentais e Repouso ativo) ou sessão contínua livre (padrão: 15 min).
3. Avalia SIMULTANEAMENTE sobre os mesmos quadros da câmera os 5 regimes de ablação
   das salvaguardas temporais de `DictionaryRunner`:
     • R1 — Sem trava temporal (1 quadro, Dwell 0,0 s, sem cooldown)
     • R2 — Estabilização curta sem cooldown (3 quadros ≈ 0,16 s, sem cooldown)
     • R3 — Estabilização curta + Cooldown (3 quadros ≈ 0,16 s + cooldown 1,0 s)
     • R4 — Sustentação Moderada + Cooldown (Dwell 0,5 s + 3q + cooldown 1,0 s)
     • R5 — Pipeline Completo do TCC (Dwell 1,0 s contínuo + 3q + cooldown 1,0 s)
4. Registra denominadores exatos (quadros totais, quadros com mão visível, tempo efetivo),
   exibe barra de sustentação ao vivo, salva prints PNG automáticos nos disparos R5 e
   checkpoints de cada fase, e exporta CSV de eventos, CSV por fase, curvas de sensibilidade
   offline (Dwell Time e limiar τ) e relatório pronto para a Seção 4.3.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENCV_LOG_LEVEL", "FATAL")
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")

import csv
import ctypes
from ctypes import wintypes
from dataclasses import dataclass
from datetime import datetime
import json
import math
from pathlib import Path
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
from dictionary_runner import DEFAULT_COOLDOWN, DEFAULT_DWELL_TIME
from gesture_classifier import (
    DEFAULT_THRESHOLD,
    GestureClassifier,
    distance_to_confidence,
)
from gesture_recognition import (
    MEDIAPIPE_AVAILABLE,
    HandGestureRecognizer,
    landmarks_to_list,
)

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_BENCH_DIR = SCRIPT_DIR / "benchmark_tcc"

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

SCENARIOS: Dict[str, Dict[str, str]] = {
    "A": {
        "name": "Cenário A — Controlado e Ideal",
        "badge": "CENÁRIO A (IDEAL)",
        "color": "#10B981",
        "bg": "#063729",
        "legend": (
            "Iluminação artificial difusa e homogênea em ambiente fechado, sem sombras fortes "
            "sobre a mão, diante de fundo uniforme de alto contraste."
        ),
    },
    "B": {
        "name": "Cenário B — Escritório / Luz Lateral",
        "badge": "CENÁRIO B (ESCRITÓRIO / LUZ LATERAL)",
        "color": "#F59E0B",
        "bg": "#3B2806",
        "legend": (
            "Ambiente típico de bancada/escritório com luz lateral e móveis/objetos ao fundo "
            "(recomendado como ambiente padrão realista de uso cotidiano no teste de Midas Touch)."
        ),
    },
    "C": {
        "name": "Cenário C — Adverso e Complexo",
        "badge": "CENÁRIO C (ADVERSO / COMPLEXO)",
        "color": "#EF4444",
        "bg": "#3F1116",
        "legend": (
            "Baixa luminosidade geral e fundo heterogêneo com texturas amadeiradas e/ou "
            "movimentação secundária no campo de visão da lente."
        ),
    },
}

GUIDED_PHASES_SPEC: List[Dict[str, object]] = [
    {
        "code": "F1_CONVERSACAO",
        "short": "Fase 1/4: Conversação",
        "title": "FASE 1/4 — Conversação Livre Gesticulando",
        "weight": 0.30,
        "color": "#3B82F6",
        "instruction": (
            "Converse naturalmente ou explique um assunto em voz alta gesticulando com uma ou "
            "duas mãos no ar, SEM sustentar de propósito os 5 gestos do dicionário."
        ),
    },
    {
        "code": "F2_DIGITACAO_MOUSE",
        "short": "Fase 2/4: Teclado e Mouse",
        "title": "FASE 2/4 — Digitação em Teclado e Uso do Mouse",
        "weight": 0.30,
        "color": "#8B5CF6",
        "instruction": (
            "Digite textos no teclado físico, alterne a mão para o mouse/touchpad e manuseie "
            "a bancada normalmente dentro do campo de visão da câmera."
        ),
    },
    {
        "code": "F3_MOVIMENTOS_COTIDIANOS",
        "short": "Fase 3/4: Gestos Incidentais",
        "title": "FASE 3/4 — Movimentos Cotidianos Incidentais",
        "weight": 0.20,
        "color": "#F59E0B",
        "instruction": (
            "Realize movimentos comuns não intencionais: ajustar óculos/cabelo, coçar o rosto, "
            "apoiar o queixo na mão, pegar um copo d'água, caneta ou celular."
        ),
    },
    {
        "code": "F4_REPOUSO_ATIVO",
        "short": "Fase 4/4: Repouso na Bancada",
        "title": "FASE 4/4 — Repouso Ativo e Reacomodação",
        "weight": 0.20,
        "color": "#10B981",
        "instruction": (
            "Permaneça assistindo/lendo a tela com os braços apoiados na mesa ou cruzados, "
            "fazendo apenas pequenas mudanças naturais de postura."
        ),
    },
]

FREE_PHASE_SPEC: List[Dict[str, object]] = [
    {
        "code": "F_UNICA_LIVRE",
        "short": "Sessão Livre Contínua",
        "title": "SESSÃO CONTÍNUA — Atividades Cotidianas Livres",
        "weight": 1.00,
        "color": "#3B82F6",
        "instruction": (
            "Alterne livremente entre conversar gesticulando, digitar no teclado, usar o mouse, "
            "ajustar óculos/rosto e repousar os braços, SEM executar gestos propositais."
        ),
    }
]

PROTOCOL_MODES = {
    "Roteiro Guiado (4 Fases Cotidianas)": "guided_4",
    "Sessão Livre Contínua (Fase Única)": "free_1",
}

EVENT_CSV_COLUMNS = [
    "event_id",
    "tempo_sessao_s",
    "fase_codigo",
    "fase_nome",
    "cenario",
    "operador",
    "gesto_disparado",
    "distancia_e",
    "confianca",
    "limiar_tau",
    "dwell_config_s",
    "disparou_R2_3q_sem_cd",
    "disparou_R3_3q_cd",
    "disparou_R4_dwell05_cd",
    "disparou_R5_completo_dwell_cd",
    "tempo_inferencia_ms",
    "tempo_classificacao_ms",
    "tempo_pipeline_ms",
    "arquivo_print",
    "timestamp",
]

PHASE_CSV_COLUMNS = [
    "fase_codigo",
    "fase_nome",
    "duracao_s",
    "quadros_totais",
    "quadros_com_mao",
    "presenca_mao_pct",
    "R1_quadros_1q_bruto",
    "R1_episodios_1q",
    "R2_disparos_3q_sem_cd",
    "R3_disparos_3q_cd",
    "R4_disparos_dwell05_cd",
    "R5_disparos_completo_dwell_cd",
    "R5_disparos_por_min",
    "FPR_aberto_bruto_mao_pct",
]

PROTOCOL_GUIDE_TEXT = """PASSO A PASSO OFICIAL — ENSAIO DE CONJUNTO ABERTO (EFEITO MIDAS TOUCH)
================================================================================

OBJETIVO CIENTÍFICO (Seção 4.3 da Monografia)
Medir com rastreabilidade completa (CSV, JSON e prints) a taxa de acionamentos
involuntários quando o operador realiza atividades cotidianas diante da câmera
SEM intenção de enviar comandos ao sistema, comparando simultaneamente sobre o
MESMO vídeo os 5 regimes de salvaguarda temporal de `DictionaryRunner`:

  • R1 (1q, Dwell 0,0 s, s/ cooldown) : falso positivo geométrico bruto por quadro;
  • R2 (3q ≈ 0,16 s, s/ cooldown)     : estabilização curta sem resfriamento;
  • R3 (3q ≈ 0,16 s + cooldown 1,0 s) : estabilização curta + cooldown (ainda vulnerável
                                        a passagens rápidas de 0,2 s–0,4 s na conversa);
  • R4 (Dwell 0,5 s + 3q + CD 1,0 s)  : atraso de ativação moderado (meio segundo);
  • R5 (Dwell 1,0 s + 3q + CD 1,0 s)  : PIPELINE COMPLETO DO TCC — exige sustentação
                                        ininterrupta por 1,0 s antes de disparar (e
                                        reinicia o ciclo de 1,0 s após cada disparo).

--------------------------------------------------------------------------------
PASSO 1 — PREPARAÇÃO DA BANCADA E DA CÂMERA (1 a 2 min)
--------------------------------------------------------------------------------
1. Posicione a webcam (ou smartphone via DroidCam em 640x480) na posição normal
   de uso na bancada, enquadrando seu tronco superior, teclado/mesa e espaço de
   gesticulação das mãos (aprox. 50 a 90 cm da lente).
2. No Card "1. Templates dos 5 Gestos" (barra lateral esquerda):
   • Se estiver usando a MESMA câmera já calibrada no `interface_bench.py`, os
     5 templates já aparecerão como "✓ 5/5 prontos" (compartilhados automaticamente).
   • Se mudou de câmera ou ângulo, clique em "Aprender / Reaprender os 5 Gestos".

--------------------------------------------------------------------------------
PASSO 2 — CONFIGURAÇÃO DO PROTOCOLO EXPERIMENTAL
--------------------------------------------------------------------------------
1. No Card "2. Roteiro e Cenário Ambiental":
   • Selecione o Cenário Ambiental correspondente à iluminação/fundo atuais
     (ex.: Cenário B para bancada de escritório real, ou A para ambiente ideal).
   • Mantenha o modo "Roteiro Guiado (4 Fases Cotidianas)" selecionado.
   • Escolha a duração total: "15m Oficial" (15 min) para o ensaio da Monografia
     (ou "1m Teste" caso queira validar rapidamente antes da sessão oficial).
2. No Card "3. Salvaguardas Avaliadas":
   • Confira os parâmetros padrão:
     Limiar τ = 0,25 | Dwell Time = 1,0 s | Sustentação = 3q | Cooldown = 1,0 s.

--------------------------------------------------------------------------------
PASSO 3 — EXECUÇÃO DAS 4 FASES COTIDIANAS (15 MINUTOS)
--------------------------------------------------------------------------------
Clique em "▶ Iniciar Ensaio Midas Touch". O banner superior guiará cada etapa:

• FASE 1/4 — Conversação Livre Gesticulando (4 min 30 s em sessão de 15 min):
  Fale naturalmente (ex.: ensaie a apresentação do próprio TCC em voz alta ou
  converse com alguém), movimentando as mãos espontaneamente para explicar ideias.
  REGRA DE OURO: NÃO sustente os 5 gestos do dicionário de propósito, mas também
  NÃO esconda nem trave as mãos artificialmente. Aja com naturalidade!

• FASE 2/4 — Digitação em Teclado e Uso do Mouse (4 min 30 s):
  Digite um texto qualquer no teclado, leve a mão ao mouse/touchpad, role páginas
  e alterne entre teclado e mouse normalmente, mantendo a câmera aberta ao fundo.

• FASE 3/4 — Movimentos Cotidianos Incidentais (3 min 00 s):
  Execute ações rotineiras de mesa: ajustar óculos ou cabelo, coçar o nariz/queixo,
  apoiar o rosto na mão, pegar um copo/garrafa de água, pegar caneta ou celular.

• FASE 4/4 — Repouso Ativo na Bancada (3 min 00 s):
  Simule leitura ou exibição de vídeo: braços apoiados sobre a mesa ou cruzados,
  com eventuais mudanças naturais de posição corporal.

--------------------------------------------------------------------------------
PASSO 4 — CONTROLES DE INTERRUPÇÃO E ARQUIVOS GERADOS
--------------------------------------------------------------------------------
• [Espaço] Pausar / Retomar: congela imediatamente o cronômetro se alguém chamar
  você ou se precisar atender à porta.
• [R] Descartar Últimos 5s: caso ocorra uma interferência externa indevida ou você
  faça um gesto do dicionário por engano consciente, descarta os últimos 5 segundos
  de quadros/eventos e recalcula todos os 5 regimes de forma limpa.
• Ao concluir os 15 minutos, a janela abre o Relatório Estatístico e salva em
  `benchmark_tcc/sessoes_midas/`:
    - `eventos_midas_<timestamp>.csv` (cada disparo R2/R3/R4/R5 auditável)
    - `telemetria_fases.csv` (quadros, presença de mão e disparos em cada fase)
    - `sensibilidade_dwell_midas.csv` (curva Dwell = 0,0s; 0,25s; 0,5s; 0,75s; 1,0s; 1,5s)
    - `sensibilidade_tau_midas.csv` (curva τ = 0,15 a 0,35)
    - `resumo_midas.json`, `resumo_midas.txt` e pasta `prints/`
"""


def safe_slug(text: str) -> str:
    trans = str.maketrans(
        "áàâãäéèêëíìîïóòôõöúùûüçÁÀÂÃÄÉÈÊËÍÌÎÏÓÒÔÕÖÚÙÛÜÇ",
        "aaaaaeeeeiiiiooooouuuucAAAAAEEEEIIIIOOOOOUUUUC",
    )
    cleaned = (text or "").translate(trans)
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", cleaned).strip("_")
    return cleaned or "item"


def wilson_ci_95(successes: int, total: int) -> Tuple[float, float]:
    if total <= 0:
        return 0.0, 0.0
    z = 1.959963984540054
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total) / denom
    return max(0.0, (center - half) * 100.0), min(100.0, (center + half) * 100.0)


def format_mmss(seconds: float) -> str:
    s = max(0, int(round(seconds)))
    return f"{s // 60:02d}:{s % 60:02d}"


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


def _strip_non_bmp_and_dingbats(text: str) -> str:
    cleaned = re.sub(r"[\U00010000-\U0010ffff✓✗✔✘⚠📸🎯🎓🏁⏸▶⏹🔄📖🛡⏳]", "", text or "")
    return re.sub(r"\s{2,}", " ", cleaned).strip()


def _fit_text_to_width(
    draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont, max_px: int
) -> str:
    if draw.textlength(text, font=font) <= max_px:
        return text
    ell = "..."
    lo, hi = 0, len(text)
    best = ell
    while lo <= hi:
        mid = (lo + hi) // 2
        cand = text[:mid].rstrip() + ell
        if draw.textlength(cand, font=font) <= max_px:
            best = cand
            lo = mid + 1
        else:
            hi = mid - 1
    return best


@dataclass
class FrameSample:
    """Registro leve por quadro processado para auditoria e ablação determinística."""

    elapsed_s: float
    dt_s: float
    phase_code: str
    phase_title: str
    had_hand: bool
    closest_code: str
    closest_label: str
    best_distance: float
    infer_ms: float
    classify_ms: float
    pipeline_ms: float
    wall_iso: str


class MidasRegimeTracker:
    """
    Replica exatamente a máquina de estados temporal de `DictionaryRunner`
    para uma tupla `(confirm_frames, dwell_time_s, cooldown_s)`.
    """

    def __init__(
        self,
        key: str,
        title: str,
        confirm_frames: int,
        dwell_time_s: float,
        cooldown_s: float,
    ):
        self.key = key
        self.title = title
        self.confirm_frames = max(1, int(confirm_frames))
        self.dwell_time_s = max(0.0, float(dwell_time_s))
        self.cooldown_s = max(0.0, float(cooldown_s))
        self.reset()

    def reset(self):
        self.pending_code: Optional[str] = None
        self.pending_label: str = ""
        self.pending_frames: int = 0
        self.pending_start_elapsed: Optional[float] = None
        self.in_episode_code: Optional[str] = None
        self.last_dispatched_code: Optional[str] = None
        self.last_dispatch_elapsed: float = -1e9
        self.dispatch_count: int = 0
        self.episode_count: int = 0
        self.per_gesture_dispatches: Dict[str, int] = {
            g["label"]: 0 for g in BENCH_GESTURES
        }
        self.per_gesture_episodes: Dict[str, int] = {
            g["label"]: 0 for g in BENCH_GESTURES
        }

    def current_dwell_progress(self, elapsed_s: float) -> Tuple[float, float]:
        """Retorna `(segundos_sustentados, progresso_0_a_1)`."""
        if not self.pending_code or self.pending_start_elapsed is None or self.pending_frames <= 0:
            return 0.0, 0.0
        held = max(0.0, elapsed_s - self.pending_start_elapsed)
        if self.dwell_time_s > 0.0:
            return held, min(1.0, held / self.dwell_time_s)
        return held, min(1.0, self.pending_frames / max(1, self.confirm_frames))

    def step(
        self,
        matched_code: Optional[str],
        matched_label: Optional[str],
        elapsed_s: float,
    ) -> Tuple[bool, bool]:
        """
        Processa um quadro e retorna `(dispatched, started_new_episode)`.
        Quando `dwell_time_s > 0` e ocorre um disparo, reinicia o ciclo de sustentação
        (`pending_frames = 0`, `pending_start_elapsed = elapsed_s`), idêntico ao `DictionaryRunner`.
        """
        if not matched_code or not matched_label:
            self.pending_code = None
            self.pending_label = ""
            self.pending_frames = 0
            self.pending_start_elapsed = None
            self.in_episode_code = None
            return False, False

        if matched_code == self.pending_code:
            self.pending_frames += 1
            if self.pending_start_elapsed is None:
                self.pending_start_elapsed = elapsed_s
        else:
            self.pending_code = matched_code
            self.pending_label = matched_label
            self.pending_frames = 1
            self.pending_start_elapsed = elapsed_s
            self.in_episode_code = None

        if self.pending_frames < self.confirm_frames:
            return False, False

        if (
            self.dwell_time_s > 0.0
            and (elapsed_s - self.pending_start_elapsed) < (self.dwell_time_s - 1e-6)
        ):
            return False, False

        new_episode = False
        if self.in_episode_code != matched_code:
            self.in_episode_code = matched_code
            self.episode_count += 1
            if matched_label in self.per_gesture_episodes:
                self.per_gesture_episodes[matched_label] += 1
            new_episode = True

        if (
            self.cooldown_s > 0.0
            and matched_code == self.last_dispatched_code
            and (elapsed_s - self.last_dispatch_elapsed) < (self.cooldown_s - 1e-6)
        ):
            return False, new_episode

        self.last_dispatched_code = matched_code
        self.last_dispatch_elapsed = elapsed_s
        self.dispatch_count += 1
        if matched_label in self.per_gesture_dispatches:
            self.per_gesture_dispatches[matched_label] += 1

        if self.dwell_time_s > 0.0:
            self.pending_frames = 0
            self.pending_start_elapsed = elapsed_s

        return True, new_episode


def build_phase_schedule(total_seconds: float, mode_key: str) -> List[Dict[str, object]]:
    specs = GUIDED_PHASES_SPEC if mode_key == "guided_4" else FREE_PHASE_SPEC
    total_s = max(5.0, float(total_seconds))
    out: List[Dict[str, object]] = []
    acc = 0.0
    for idx, sp in enumerate(specs):
        dur = total_s * float(sp["weight"]) if idx < len(specs) - 1 else max(0.0, total_s - acc)
        start_s = acc
        end_s = acc + dur
        acc = end_s
        out.append(
            {
                "index": idx,
                "code": str(sp["code"]),
                "short": str(sp["short"]),
                "title": str(sp["title"]),
                "instruction": str(sp["instruction"]),
                "color": str(sp["color"]),
                "start_s": start_s,
                "end_s": end_s,
                "duration_s": dur,
            }
        )
    return out


def evaluate_midas_samples(
    samples: List[FrameSample],
    threshold_tau: float,
    min_confidence: float,
    confirmation_frames: int,
    dwell_time_s: float,
    cooldown_s: float,
    phases: List[Dict[str, object]],
    scenario_key: str = "B",
    operator: str = "Autor",
    planned_duration_s: float = 900.0,
    existing_prints_by_elapsed: Optional[Dict[float, str]] = None,
) -> Tuple[dict, List[dict], List[dict], List[dict], List[dict]]:
    """
    Avalia deterministicamente uma sequência de `FrameSample` nos 5 regimes de ablação
    e gera `(summary, event_rows, phase_rows, dwell_sensitivity_rows, tau_sensitivity_rows)`.
    """
    prints_map = existing_prints_by_elapsed or {}
    q = max(1, int(confirmation_frames))
    dw = max(0.0, float(dwell_time_s))
    cd = max(0.1, float(cooldown_s))

    r1 = MidasRegimeTracker("R1", "Bruto (1q, 0,0s, s/ CD)", 1, 0.0, 0.0)
    r2 = MidasRegimeTracker("R2", f"Apenas {q}q s/ CD", q, 0.0, 0.0)
    r3 = MidasRegimeTracker("R3", f"Curto ({q}q + CD {cd:.1f}s)", q, 0.0, cd)
    r4 = MidasRegimeTracker("R4", f"Dwell 0,5s + {q}q + CD {cd:.1f}s", q, 0.5, cd)
    r5 = MidasRegimeTracker("R5", f"Completo (Dwell {dw:.1f}s + {q}q + CD {cd:.1f}s)", q, dw, cd)

    phase_stats: Dict[str, dict] = {}
    for ph in phases:
        pcode = str(ph["code"])
        phase_stats[pcode] = {
            "fase_codigo": pcode,
            "fase_nome": str(ph["short"]),
            "duracao_s": 0.0,
            "quadros_totais": 0,
            "quadros_com_mao": 0,
            "R1_quadros_1q_bruto": 0,
            "R1_episodios_1q": 0,
            "R2_disparos_3q_sem_cd": 0,
            "R3_disparos_3q_cd": 0,
            "R4_disparos_dwell05_cd": 0,
            "R5_disparos_completo_dwell_cd": 0,
        }

    event_rows: List[dict] = []
    total_frames = len(samples)
    frames_with_hand = 0
    frames_geom_matched = 0

    for smp in samples:
        pcode = smp.phase_code
        if pcode not in phase_stats:
            phase_stats[pcode] = {
                "fase_codigo": pcode,
                "fase_nome": smp.phase_title,
                "duracao_s": 0.0,
                "quadros_totais": 0,
                "quadros_com_mao": 0,
                "R1_quadros_1q_bruto": 0,
                "R1_episodios_1q": 0,
                "R2_disparos_3q_sem_cd": 0,
                "R3_disparos_3q_cd": 0,
                "R4_disparos_dwell05_cd": 0,
                "R5_disparos_completo_dwell_cd": 0,
            }
        ps = phase_stats[pcode]
        ps["quadros_totais"] += 1
        ps["duracao_s"] += smp.dt_s

        matched_code: Optional[str] = None
        matched_label: Optional[str] = None
        conf_val = 0.0

        if smp.had_hand:
            frames_with_hand += 1
            ps["quadros_com_mao"] += 1
            if math.isfinite(smp.best_distance) and smp.closest_code:
                conf_val = distance_to_confidence(smp.best_distance, threshold_tau)
                if smp.best_distance < threshold_tau and conf_val >= min_confidence:
                    matched_code = smp.closest_code
                    matched_label = smp.closest_label
                    frames_geom_matched += 1

        d1, ep1 = r1.step(matched_code, matched_label, smp.elapsed_s)
        d2, _ = r2.step(matched_code, matched_label, smp.elapsed_s)
        d3, _ = r3.step(matched_code, matched_label, smp.elapsed_s)
        d4, _ = r4.step(matched_code, matched_label, smp.elapsed_s)
        d5, _ = r5.step(matched_code, matched_label, smp.elapsed_s)

        if d1:
            ps["R1_quadros_1q_bruto"] += 1
        if ep1:
            ps["R1_episodios_1q"] += 1
        if d2:
            ps["R2_disparos_3q_sem_cd"] += 1
        if d3:
            ps["R3_disparos_3q_cd"] += 1
        if d4:
            ps["R4_disparos_dwell05_cd"] += 1
        if d5:
            ps["R5_disparos_completo_dwell_cd"] += 1

        if d2 or d3 or d4 or d5:
            ev_id = len(event_rows) + 1
            key_t = round(smp.elapsed_s, 3)
            event_rows.append(
                {
                    "event_id": ev_id,
                    "tempo_sessao_s": round(smp.elapsed_s, 3),
                    "fase_codigo": smp.phase_code,
                    "fase_nome": smp.phase_title,
                    "cenario": scenario_key,
                    "operador": operator,
                    "gesto_disparado": matched_label or "",
                    "distancia_e": round(smp.best_distance, 4),
                    "confianca": round(conf_val, 4),
                    "limiar_tau": round(threshold_tau, 2),
                    "dwell_config_s": round(dw, 2),
                    "disparou_R2_3q_sem_cd": "true" if d2 else "false",
                    "disparou_R3_3q_cd": "true" if d3 else "false",
                    "disparou_R4_dwell05_cd": "true" if d4 else "false",
                    "disparou_R5_completo_dwell_cd": "true" if d5 else "false",
                    "tempo_inferencia_ms": round(smp.infer_ms, 2),
                    "tempo_classificacao_ms": round(smp.classify_ms, 3),
                    "tempo_pipeline_ms": round(smp.pipeline_ms, 2),
                    "arquivo_print": prints_map.get(key_t, ""),
                    "timestamp": smp.wall_iso,
                }
            )

    elapsed_total_s = samples[-1].elapsed_s if samples else 0.0
    elapsed_min = elapsed_total_s / 60.0 if elapsed_total_s > 0 else 0.0

    def _per_min(cnt: int) -> float:
        return round(cnt / elapsed_min, 3) if elapsed_min > 0 else 0.0

    def _red(cnt: int, base: int) -> float:
        if base > 0:
            return round((1.0 - cnt / base) * 100.0, 2)
        return 100.0 if cnt == 0 else 0.0

    fpr_hand_raw = (frames_geom_matched / frames_with_hand * 100.0) if frames_with_hand > 0 else 0.0
    fpr_all_raw = (frames_geom_matched / total_frames * 100.0) if total_frames > 0 else 0.0
    ci_raw_lo, ci_raw_hi = wilson_ci_95(frames_geom_matched, frames_with_hand)

    phase_rows: List[dict] = []
    for ph in phases:
        pcode = str(ph["code"])
        ps = phase_stats[pcode]
        dur_p = float(ps["duracao_s"])
        q_tot = int(ps["quadros_totais"])
        q_mao = int(ps["quadros_com_mao"])
        r5_p = int(ps["R5_disparos_completo_dwell_cd"])
        phase_rows.append(
            {
                "fase_codigo": pcode,
                "fase_nome": ps["fase_nome"],
                "duracao_s": round(dur_p, 2),
                "quadros_totais": q_tot,
                "quadros_com_mao": q_mao,
                "presenca_mao_pct": round((q_mao / q_tot * 100.0) if q_tot > 0 else 0.0, 2),
                "R1_quadros_1q_bruto": ps["R1_quadros_1q_bruto"],
                "R1_episodios_1q": ps["R1_episodios_1q"],
                "R2_disparos_3q_sem_cd": ps["R2_disparos_3q_sem_cd"],
                "R3_disparos_3q_cd": ps["R3_disparos_3q_cd"],
                "R4_disparos_dwell05_cd": ps["R4_disparos_dwell05_cd"],
                "R5_disparos_completo_dwell_cd": r5_p,
                "R5_disparos_por_min": round((r5_p / (dur_p / 60.0)) if dur_p > 0 else 0.0, 3),
                "FPR_aberto_bruto_mao_pct": round(
                    (ps["R1_quadros_1q_bruto"] / q_mao * 100.0) if q_mao > 0 else 0.0, 3
                ),
            }
        )

    # Curva 1: Sensibilidade ao Dwell Time (0.0s até 1.5s) com τ fixo no valor ensaiado
    dwell_grid = sorted({0.0, 0.25, 0.50, 0.75, round(dw, 2), 1.50})
    dwell_sensitivity_rows: List[dict] = []
    for dw_cand in dwell_grid:
        t_no_cd = MidasRegimeTracker("nc", "", q, dw_cand, 0.0)
        t_cd = MidasRegimeTracker("wc", "", q, dw_cand, cd)
        for smp in samples:
            mc, ml = None, None
            if smp.had_hand and math.isfinite(smp.best_distance) and smp.closest_code:
                c_v = distance_to_confidence(smp.best_distance, threshold_tau)
                if smp.best_distance < threshold_tau and c_v >= min_confidence:
                    mc, ml = smp.closest_code, smp.closest_label
            t_no_cd.step(mc, ml, smp.elapsed_s)
            t_cd.step(mc, ml, smp.elapsed_s)
        dwell_sensitivity_rows.append(
            {
                "dwell_time_s": round(dw_cand, 2),
                "disparos_sem_cooldown": t_no_cd.dispatch_count,
                "disparos_com_cooldown": t_cd.dispatch_count,
                "disparos_por_min_com_cooldown": _per_min(t_cd.dispatch_count),
                "reducao_vs_3q_cd_pct": _red(t_cd.dispatch_count, r3.dispatch_count),
                "reducao_vs_bruto_pct": _red(t_cd.dispatch_count, r1.dispatch_count),
            }
        )

    # Curva 2: Sensibilidade ao Limiar τ (0.15 até 0.35) sobre os mesmos quadros
    tau_grid = sorted({0.15, 0.20, round(threshold_tau, 2), 0.30, 0.35})
    tau_sensitivity_rows: List[dict] = []
    for tau_cand in tau_grid:
        s1 = MidasRegimeTracker("s1", "", 1, 0.0, 0.0)
        s3 = MidasRegimeTracker("s3", "", q, 0.0, cd)
        s4 = MidasRegimeTracker("s4", "", q, 0.5, cd)
        s5 = MidasRegimeTracker("s5", "", q, dw, cd)
        for smp in samples:
            mc, ml = None, None
            if smp.had_hand and math.isfinite(smp.best_distance) and smp.closest_code:
                c_cand = distance_to_confidence(smp.best_distance, tau_cand)
                if smp.best_distance < tau_cand and c_cand >= min_confidence:
                    mc, ml = smp.closest_code, smp.closest_label
            s1.step(mc, ml, smp.elapsed_s)
            s3.step(mc, ml, smp.elapsed_s)
            s4.step(mc, ml, smp.elapsed_s)
            s5.step(mc, ml, smp.elapsed_s)
        tau_sensitivity_rows.append(
            {
                "limiar_tau": round(tau_cand, 2),
                "FPR_aberto_bruto_mao_pct": round(
                    (s1.dispatch_count / frames_with_hand * 100.0)
                    if frames_with_hand > 0
                    else 0.0,
                    3,
                ),
                "R1_quadros_1q_bruto": s1.dispatch_count,
                "R3_disparos_3q_cd": s3.dispatch_count,
                "R4_disparos_dwell05_cd": s4.dispatch_count,
                "R5_disparos_completo_dwell_cd": s5.dispatch_count,
                "R5_disparos_por_min": _per_min(s5.dispatch_count),
            }
        )

    def _lat_stats(vals: List[float]) -> dict:
        clean = [v for v in vals if v > 0]
        if not clean:
            return {
                "mean_ms": 0.0,
                "median_ms": 0.0,
                "sd_ms": 0.0,
                "p95_ms": 0.0,
                "max_ms": 0.0,
                "n": 0,
            }
        return {
            "mean_ms": round(statistics.mean(clean), 2),
            "median_ms": round(statistics.median(clean), 2),
            "sd_ms": round(statistics.stdev(clean), 2) if len(clean) > 1 else 0.0,
            "p95_ms": round(float(np.percentile(clean, 95)), 2),
            "max_ms": round(max(clean), 2),
            "n": len(clean),
        }

    per_gesture_summary = {}
    for g in BENCH_GESTURES:
        lbl = g["label"]
        per_gesture_summary[lbl] = {
            "R1_quadros_1q_bruto": r1.per_gesture_dispatches[lbl],
            "R1_episodios_1q": r1.per_gesture_episodes[lbl],
            "R2_disparos_3q_sem_cd": r2.per_gesture_dispatches[lbl],
            "R3_disparos_3q_cd": r3.per_gesture_dispatches[lbl],
            "R4_disparos_dwell05_cd": r4.per_gesture_dispatches[lbl],
            "R5_disparos_completo_dwell_cd": r5.per_gesture_dispatches[lbl],
        }

    summary = {
        "cenario": scenario_key,
        "cenario_nome": SCENARIOS.get(scenario_key, SCENARIOS["B"])["name"],
        "operador": operator,
        "parametros": {
            "threshold_tau": round(threshold_tau, 2),
            "min_confidence": round(min_confidence, 2),
            "confirmation_frames": q,
            "dwell_time_s": round(dw, 2),
            "cooldown_s": round(cd, 2),
            "duracao_planejada_s": round(planned_duration_s, 1),
        },
        "denominadores": {
            "duracao_efetiva_s": round(elapsed_total_s, 2),
            "duracao_efetiva_min": round(elapsed_min, 3),
            "quadros_totais": total_frames,
            "quadros_com_mao": frames_with_hand,
            "presenca_mao_pct": round(
                (frames_with_hand / total_frames * 100.0) if total_frames > 0 else 0.0, 2
            ),
            "fps_efetivo_medio": round(
                (total_frames / elapsed_total_s) if elapsed_total_s > 0 else 0.0, 2
            ),
        },
        "ablacao_salvaguardas": {
            "R1_bruto_1q_sem_cooldown": {
                "disparos_quadros": r1.dispatch_count,
                "disparos_por_min": _per_min(r1.dispatch_count),
                "episodios_entrada": r1.episode_count,
                "fpr_sobre_quadros_mao_pct": round(fpr_hand_raw, 3),
                "ic95_wilson_quadros_mao_pct": [round(ci_raw_lo, 3), round(ci_raw_hi, 3)],
                "fpr_sobre_quadros_totais_pct": round(fpr_all_raw, 3),
            },
            "R2_estabilizacao_3q_sem_cooldown": {
                "disparos": r2.dispatch_count,
                "disparos_por_min": _per_min(r2.dispatch_count),
                "episodios_3q": r2.episode_count,
            },
            "R3_estabilizacao_3q_com_cooldown": {
                "disparos": r3.dispatch_count,
                "disparos_por_min": _per_min(r3.dispatch_count),
            },
            "R4_dwell_05s_com_cooldown": {
                "disparos": r4.dispatch_count,
                "disparos_por_min": _per_min(r4.dispatch_count),
                "reducao_vs_R3_3q_cd_pct": _red(r4.dispatch_count, r3.dispatch_count),
            },
            "R5_completo_dwell_com_cooldown": {
                "dwell_time_s": round(dw, 2),
                "disparos": r5.dispatch_count,
                "disparos_por_min": _per_min(r5.dispatch_count),
                "reducao_vs_R1_bruto_pct": _red(r5.dispatch_count, r1.dispatch_count),
                "reducao_vs_R2_3q_sem_cd_pct": _red(r5.dispatch_count, r2.dispatch_count),
                "reducao_vs_R3_3q_cd_pct": _red(r5.dispatch_count, r3.dispatch_count),
            },
        },
        "latencia_inferencia": _lat_stats([s.infer_ms for s in samples]),
        "latencia_classificacao": _lat_stats([s.classify_ms for s in samples if s.had_hand]),
        "latencia_pipeline_quadro": _lat_stats([s.pipeline_ms for s in samples]),
        "por_gesto": per_gesture_summary,
        "por_fase": phase_rows,
        "sensibilidade_dwell": dwell_sensitivity_rows,
        "sensibilidade_tau": tau_sensitivity_rows,
    }
    return summary, event_rows, phase_rows, dwell_sensitivity_rows, tau_sensitivity_rows


def render_annotated_midas_frame(
    frame_bgr: np.ndarray,
    scenario_key: str,
    header_title: str,
    header_sub: str,
    elapsed_s: float = 0.0,
    planned_s: float = 0.0,
    had_hand: bool = False,
    closest_label: str = "",
    distance_e: Optional[float] = None,
    threshold_tau: float = 0.25,
    confidence: Optional[float] = None,
    inference_ms: float = 0.0,
    r3_count: int = 0,
    r5_count: int = 0,
    dwell_held_s: float = 0.0,
    dwell_req_s: float = 1.0,
    trigger_alert_label: Optional[str] = None,
) -> Image.Image:
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    base = Image.fromarray(rgb)
    w, h = base.size

    top_h = 66
    bot_h = 76
    canvas = Image.new("RGB", (w, h + top_h + bot_h), (15, 17, 23))
    canvas.paste(base, (0, top_h))

    draw = ImageDraw.Draw(canvas)
    f_bold_lg = _load_pil_font(14, bold=True)
    f_bold_md = _load_pil_font(12, bold=True)
    f_reg_sm = _load_pil_font(11, bold=False)
    f_badge = _load_pil_font(11, bold=True)

    scen = SCENARIOS.get(scenario_key, SCENARIOS["B"])

    draw.rectangle([(0, 0), (w, top_h)], fill=(22, 26, 38))
    draw.line([(0, top_h - 1), (w, top_h - 1)], fill=scen["color"], width=2)

    badge_txt = f"MIDAS TOUCH • {scen['badge']}"
    tw_b = int(draw.textlength(badge_txt, font=f_badge))
    draw.rounded_rectangle(
        [(10, 8), (24 + tw_b, 30)],
        radius=5,
        fill=scen["bg"],
        outline=scen["color"],
        width=1,
    )
    draw.text((17, 11), badge_txt, font=f_badge, fill=scen["color"])

    if planned_s > 0:
        timer_txt = f"Tempo: {format_mmss(elapsed_s)} / {format_mmss(planned_s)}"
        tw_t = int(draw.textlength(timer_txt, font=f_bold_md))
        draw.text((w - tw_t - 12, 10), timer_txt, font=f_bold_md, fill=(226, 232, 240))

    clean_hdr = _fit_text_to_width(
        draw, _strip_non_bmp_and_dingbats(header_title), f_bold_lg, w - 24
    )
    draw.text((12, 37), clean_hdr, font=f_bold_lg, fill=(248, 250, 252))

    # Selo superior no vídeo: Vermelho (disparou R5), Amarelo (sustentando < Dwell) ou Verde (seguro)
    if trigger_alert_label:
        alert_txt = f"DISPARO INVOLUNTÁRIO (Dwell {dwell_req_s:.1f}s): {trigger_alert_label}"
        tw_a = int(draw.textlength(alert_txt, font=f_bold_md))
        draw.rounded_rectangle(
            [(12, top_h + 12), (min(w - 12, 48 + tw_a), top_h + 48)],
            radius=8,
            fill=(127, 29, 29),
            outline=(239, 68, 68),
            width=2,
        )
        ix, iy = 24, top_h + 30
        draw.line([(ix, iy - 6), (ix + 12, iy + 6)], fill=(252, 165, 165), width=3)
        draw.line([(ix + 12, iy - 6), (ix, iy + 6)], fill=(252, 165, 165), width=3)
        draw.text((42, top_h + 21), alert_txt, font=f_bold_md, fill=(255, 255, 255))
    elif planned_s > 0 and dwell_req_s > 0 and 0.02 < dwell_held_s < dwell_req_s and closest_label:
        hold_txt = f"TRAVA DWELL SEGURANDO: {closest_label} ({dwell_held_s:.2f}s / {dwell_req_s:.1f}s)"
        tw_h = int(draw.textlength(hold_txt, font=f_badge))
        bx1, bx2 = 12, min(w - 12, 28 + tw_h)
        draw.rounded_rectangle(
            [(bx1, top_h + 10), (bx2, top_h + 42)],
            radius=6,
            fill=(59, 40, 6),
            outline=(245, 158, 11),
            width=1,
        )
        draw.text((20, top_h + 13), hold_txt, font=f_badge, fill=(253, 230, 138))
        prog_w = int((bx2 - bx1 - 16) * min(1.0, dwell_held_s / dwell_req_s))
        draw.rectangle([(20, top_h + 33), (bx2 - 8, top_h + 37)], fill=(30, 41, 59))
        if prog_w > 0:
            draw.rectangle([(20, top_h + 33), (20 + prog_w, top_h + 37)], fill=(245, 158, 11))
    elif planned_s > 0:
        ok_txt = f"CONJUNTO ABERTO • PROTEGIDO (DWELL {dwell_req_s:.1f}s + CD)"
        tw_o = int(draw.textlength(ok_txt, font=f_badge))
        draw.rounded_rectangle(
            [(12, top_h + 10), (28 + tw_o, top_h + 36)],
            radius=6,
            fill=(10, 46, 36),
            outline=(16, 185, 129),
            width=1,
        )
        draw.text((20, top_h + 15), ok_txt, font=f_badge, fill=(167, 243, 208))

    y0 = top_h + h
    bot_bg = (54, 16, 20) if trigger_alert_label else (22, 26, 38)
    bot_bd = (239, 68, 68) if trigger_alert_label else (45, 51, 72)
    draw.rectangle([(0, y0), (w, y0 + bot_h)], fill=bot_bg)
    draw.line([(0, y0), (w, y0)], fill=bot_bd, width=2)

    if had_hand and closest_label:
        state_str = (
            f"Mão visível | Mais próximo: {closest_label}"
            f"{' (< τ)' if (distance_e is not None and distance_e < threshold_tau) else ' (rejeitado ≥ τ)'}"
        )
    elif planned_s > 0:
        state_str = "Sem mão detectada no quadro atual  |  Monitorando atividades cotidianas..."
    else:
        state_str = _strip_non_bmp_and_dingbats(header_sub) or "Pronto para iniciar ensaio anti-Midas Touch."

    dist_str = f"{distance_e:.3f}" if distance_e is not None and math.isfinite(distance_e) else "—"
    conf_str = f"{confidence:.0%}" if confidence is not None else "—"
    line2 = (
        f"E = {dist_str} (τ = {threshold_tau:.2f}) | Conf: {conf_str} | "
        f"Só 3q+CD: {r3_count} | Completo ({dwell_req_s:.1f}s+CD): {r5_count} | Inf: {inference_ms:.1f} ms"
    )

    draw.text(
        (12, y0 + 12),
        _fit_text_to_width(draw, state_str, f_bold_md, w - 24),
        font=f_bold_md,
        fill=(248, 250, 252),
    )
    draw.text(
        (12, y0 + 42),
        _fit_text_to_width(draw, line2, f_reg_sm, w - 24),
        font=f_reg_sm,
        fill=(203, 213, 225),
    )
    return canvas


class MidasBenchmarkApp(ctk.CTk):
    """Interface dedicada para o ensaio de Conjunto Aberto (Midas Touch) do TCC."""

    def __init__(self):
        super().__init__()

        self.title("TCC UNIFEI — Benchmark Anti-Midas Touch (Dwell Time & Ablação)")
        self.geometry("1540x900")
        self.minsize(1240, 760)
        self.configure(fg_color=COLORS["bg_primary"])

        self.bench_dir = DEFAULT_BENCH_DIR
        self._ensure_bench_dirs()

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

        # Salvaguardas padrão (alinhadas ao DictionaryRunner atualizado)
        self.threshold = DEFAULT_THRESHOLD
        self.min_confidence = 0.20
        self.confirmation_frames = 3
        self.dwell_time_s = DEFAULT_DWELL_TIME
        self.cooldown_s = DEFAULT_COOLDOWN
        self.bench_dict = self._load_or_init_bench_dict()
        self.classifier: Optional[GestureClassifier] = None
        self._rebuild_classifier()

        # Aprendizado dos 5 gestos
        self._learn_active = False
        self._learn_queue: List[int] = []
        self._learn_current_idx: Optional[int] = None
        self._learn_phase = "IDLE"
        self._learn_phase_end = 0.0
        self._learn_samples: List[np.ndarray] = []
        self._learn_handedness: List[str] = []
        self._learn_target_samples = 10

        # Sessão Midas Touch
        self.scenario_key = "B"
        self._bench_running = False
        self._bench_paused = False
        self._planned_duration_s = 15.0 * 60.0
        self._active_elapsed_s = 0.0
        self._last_tick_pc: Optional[float] = None
        self._phases: List[Dict[str, object]] = build_phase_schedule(900.0, "guided_4")
        self._phase_checkpoints_saved: set = set()
        self._save_prints = True

        self._alert_until_pc = 0.0
        self._alert_label: Optional[str] = None

        self.frame_samples: List[FrameSample] = []
        self.prints_by_elapsed: Dict[float, str] = {}
        self._init_live_trackers()
        self._live_frames_hand = 0

        self.session_dir: Optional[Path] = None
        self.prints_dir: Optional[Path] = None
        self.events_csv_path: Optional[Path] = None
        self._last_flush_pc = 0.0

        self.f_title = ctk.CTkFont(family="Segoe UI", size=18, weight="bold")
        self.f_banner = ctk.CTkFont(family="Segoe UI", size=20, weight="bold")
        self.f_sub = ctk.CTkFont(family="Segoe UI", size=12)
        self.f_sec = ctk.CTkFont(family="Segoe UI", size=13, weight="bold")
        self.f_lbl = ctk.CTkFont(family="Segoe UI", size=12)
        self.f_bold = ctk.CTkFont(family="Segoe UI", size=12, weight="bold")
        self.f_small = ctk.CTkFont(family="Segoe UI", size=11)

        self.grid_columnconfigure(0, weight=0, minsize=415)
        self.grid_columnconfigure(1, weight=1)
        self.grid_columnconfigure(2, weight=0, minsize=365)
        self.grid_rowconfigure(0, weight=1)

        self._build_sidebar()
        self._build_center_area()
        self._build_right_panel()

        self._refresh_gesture_cards_ui()
        self._on_scenario_change("Cenário B")
        self._update_scoreboard_ui()

        self.bind("<space>", self._on_key_space)
        self.bind("<KeyPress-r>", self._on_key_discard_5s)
        self.bind("<KeyPress-R>", self._on_key_discard_5s)
        self.bind("<Escape>", self._on_key_escape)

        self.protocol("WM_DELETE_WINDOW", self.on_closing)
        self.scan_cameras_async()
        self.after(30, self._update_loop)

    def _init_live_trackers(self):
        q = self.confirmation_frames
        dw = self.dwell_time_s
        cd = self.cooldown_s
        self._r1 = MidasRegimeTracker("R1", "", 1, 0.0, 0.0)
        self._r2 = MidasRegimeTracker("R2", "", q, 0.0, 0.0)
        self._r3 = MidasRegimeTracker("R3", "", q, 0.0, cd)
        self._r4 = MidasRegimeTracker("R4", "", q, 0.5, cd)
        self._r5 = MidasRegimeTracker("R5", "", q, dw, cd)

    @property
    def templates_dir(self) -> Path:
        return self.bench_dir / "templates"

    @property
    def sessions_midas_dir(self) -> Path:
        return self.bench_dir / "sessoes_midas"

    @property
    def bench_dict_path(self) -> Path:
        return self.templates_dir / "bench_dictionary.json"

    def _ensure_bench_dirs(self):
        (self.bench_dir / "templates").mkdir(parents=True, exist_ok=True)
        (self.bench_dir / "sessoes_midas").mkdir(parents=True, exist_ok=True)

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
    # Coluna Esquerda
    # ==================================================================
    def _build_sidebar(self):
        outer = ctk.CTkFrame(self, fg_color=COLORS["bg_secondary"], corner_radius=0, width=415)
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

        hdr = ctk.CTkFrame(sb, fg_color="transparent")
        hdr.pack(fill="x", padx=14, pady=(12, 6))
        ctk.CTkLabel(
            hdr,
            text="🛡 Benchmark — Efeito Midas Touch",
            font=self.f_title,
            text_color=COLORS["accent_blue"],
        ).pack(anchor="w")
        ctk.CTkLabel(
            hdr,
            text="Conjunto aberto (15 min) com Dwell Time (1,0 s) e ablação",
            font=self.f_small,
            text_color=COLORS["text_muted"],
        ).pack(anchor="w")

        ctk.CTkButton(
            sb,
            text="📖 Abrir Passo a Passo Oficial do Teste (Como Executar)",
            height=34,
            font=self.f_bold,
            fg_color="#0F766E",
            hover_color="#0D9488",
            command=self._show_protocol_guide_dialog,
        ).pack(fill="x", padx=12, pady=(2, 6))

        # Card 0: Câmera e Pasta
        card_io = self._make_card(sb)
        row_cam_hdr = ctk.CTkFrame(card_io, fg_color="transparent")
        row_cam_hdr.pack(fill="x", padx=12, pady=(10, 4))
        ctk.CTkLabel(row_cam_hdr, text="📹 Câmera e Pasta de Saída", font=self.f_sec).pack(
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
            text=f"📁 {self._short_path(self.sessions_midas_dir)}",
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

        # Card 1: Templates
        card_learn = self._make_card(sb)
        lhdr = ctk.CTkFrame(card_learn, fg_color="transparent")
        lhdr.pack(fill="x", padx=12, pady=(10, 4))
        ctk.CTkLabel(lhdr, text="1. Templates dos 5 Gestos", font=self.f_sec).pack(side="left")
        self.lbl_learn_summary = ctk.CTkLabel(
            lhdr, text="0/5 prontos", font=self.f_small, text_color=COLORS["accent_yellow"]
        )
        self.lbl_learn_summary.pack(side="right")

        ctk.CTkLabel(
            card_learn,
            text="Reutiliza os templates do benchmark principal. Reaprenda apenas se mudou de câmera:",
            font=self.f_small,
            text_color=COLORS["text_muted"],
            wraplength=360,
            justify="left",
        ).pack(padx=12, pady=(0, 6), anchor="w")

        self.btn_learn_all = ctk.CTkButton(
            card_learn,
            text="🎓 Aprender / Reaprender os 5 Gestos",
            height=32,
            font=self.f_bold,
            fg_color=COLORS["accent_purple"],
            hover_color="#7C3AED",
            command=self.start_learn_all,
        )
        self.btn_learn_all.pack(fill="x", padx=12, pady=(0, 6))

        self.gesture_row_widgets: List[dict] = []
        for idx, g in enumerate(BENCH_GESTURES):
            row = ctk.CTkFrame(
                card_learn,
                fg_color=COLORS["bg_input"],
                corner_radius=6,
                border_width=1,
                border_color=COLORS["border"],
            )
            row.pack(fill="x", padx=12, pady=2)
            row.grid_columnconfigure(1, weight=1)

            dot = ctk.CTkLabel(
                row, text="○", width=20, font=self.f_bold, text_color=COLORS["text_muted"]
            )
            dot.grid(row=0, column=0, padx=(8, 2), pady=5)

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
                height=24,
                font=self.f_small,
                fg_color="#334155",
                hover_color=COLORS["accent_blue"],
                command=lambda i=idx: self.start_learn_single(i),
            )
            btn.grid(row=0, column=3, padx=(2, 8), pady=4)
            self.gesture_row_widgets.append({"dot": dot, "lbl": lbl, "meta": meta, "btn": btn})

        ctk.CTkFrame(card_learn, fg_color="transparent", height=5).pack()

        # Card 2: Roteiro e Cenário
        card_scen = self._make_card(sb)
        ctk.CTkLabel(
            card_scen, text="2. Roteiro e Cenário Ambiental", font=self.f_sec
        ).pack(padx=12, pady=(10, 6), anchor="w")

        self.scen_seg = ctk.CTkSegmentedButton(
            card_scen,
            values=["Cenário A", "Cenário B", "Cenário C"],
            command=self._on_scenario_change,
            font=self.f_bold,
            height=32,
            selected_color=COLORS["accent_blue"],
            selected_hover_color=COLORS["accent_blue_hover"],
        )
        self.scen_seg.set("Cenário B")
        self.scen_seg.pack(fill="x", padx=12, pady=(0, 6))

        self.scen_legend_box = ctk.CTkFrame(
            card_scen,
            fg_color=SCENARIOS["B"]["bg"],
            corner_radius=8,
            border_width=1,
            border_color=SCENARIOS["B"]["color"],
        )
        self.scen_legend_box.pack(fill="x", padx=12, pady=(0, 8))

        self.lbl_scen_title = ctk.CTkLabel(
            self.scen_legend_box,
            text=SCENARIOS["B"]["name"],
            font=self.f_bold,
            text_color=SCENARIOS["B"]["color"],
            anchor="w",
        )
        self.lbl_scen_title.pack(fill="x", padx=10, pady=(6, 2))

        self.lbl_scen_desc = ctk.CTkLabel(
            self.scen_legend_box,
            text=SCENARIOS["B"]["legend"],
            font=self.f_small,
            text_color=COLORS["text_primary"],
            wraplength=342,
            justify="left",
            anchor="w",
        )
        self.lbl_scen_desc.pack(fill="x", padx=10, pady=(0, 6))

        ctk.CTkLabel(
            card_scen,
            text="Modo de condução das atividades cotidianas:",
            font=self.f_small,
            text_color=COLORS["text_secondary"],
        ).pack(padx=12, pady=(0, 2), anchor="w")
        self.combo_protocol = ctk.CTkComboBox(
            card_scen,
            values=list(PROTOCOL_MODES.keys()),
            font=self.f_lbl,
            height=30,
            fg_color=COLORS["bg_input"],
            border_color=COLORS["border"],
        )
        self.combo_protocol.set("Roteiro Guiado (4 Fases Cotidianas)")
        self.combo_protocol.pack(fill="x", padx=12, pady=(0, 8))

        dur_grid = ctk.CTkFrame(card_scen, fg_color="transparent")
        dur_grid.pack(fill="x", padx=12, pady=(0, 4))
        dur_grid.grid_columnconfigure((0, 1), weight=1)
        ctk.CTkLabel(
            dur_grid, text="Operador:", font=self.f_small, text_color=COLORS["text_secondary"]
        ).grid(row=0, column=0, sticky="w")
        ctk.CTkLabel(
            dur_grid, text="Duração (min):", font=self.f_small, text_color=COLORS["text_secondary"]
        ).grid(row=0, column=1, sticky="w", padx=(8, 0))

        self.entry_operator = ctk.CTkEntry(
            dur_grid, height=28, font=self.f_lbl, fg_color=COLORS["bg_input"], border_color=COLORS["border"]
        )
        self.entry_operator.insert(0, "Autor")
        self.entry_operator.grid(row=1, column=0, sticky="ew", pady=(2, 0))

        self.entry_duration_min = ctk.CTkEntry(
            dur_grid, height=28, font=self.f_lbl, fg_color=COLORS["bg_input"], border_color=COLORS["border"]
        )
        self.entry_duration_min.insert(0, "15")
        self.entry_duration_min.grid(row=1, column=1, sticky="ew", padx=(8, 0), pady=(2, 0))

        dur_presets = ctk.CTkFrame(card_scen, fg_color="transparent")
        dur_presets.pack(fill="x", padx=12, pady=(4, 10))
        ctk.CTkLabel(
            dur_presets, text="Atalhos:", font=self.f_small, text_color=COLORS["text_muted"]
        ).pack(side="left")
        for mins, txt in ((15, "15m Oficial"), (5, "5m"), (3, "3m"), (1, "1m Teste")):
            ctk.CTkButton(
                dur_presets,
                text=txt,
                width=68 if mins in (15, 1) else 40,
                height=22,
                font=self.f_small,
                fg_color="#334155",
                hover_color=COLORS["accent_blue"],
                command=lambda m=mins: self._set_duration_preset(m),
            ).pack(side="right", padx=2)

        # Card 3: Salvaguardas Avaliadas
        card_cfg = self._make_card(sb)
        ctk.CTkLabel(
            card_cfg, text="3. Salvaguardas Avaliadas (Ablação)", font=self.f_sec
        ).pack(padx=12, pady=(10, 6), anchor="w")

        tau_hdr = ctk.CTkFrame(card_cfg, fg_color="transparent")
        tau_hdr.pack(fill="x", padx=12)
        ctk.CTkLabel(
            tau_hdr, text="Limiar Geométrico (τ):", font=self.f_small, text_color=COLORS["text_secondary"]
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

        grid_s = ctk.CTkFrame(card_cfg, fg_color="transparent")
        grid_s.pack(fill="x", padx=12, pady=(0, 6))
        grid_s.grid_columnconfigure((0, 1, 2, 3), weight=1)

        ctk.CTkLabel(
            grid_s, text="Dwell (s):", font=self.f_small, text_color=COLORS["accent_yellow"]
        ).grid(row=0, column=0, sticky="w")
        ctk.CTkLabel(
            grid_s, text="Cooldown (s):", font=self.f_small, text_color=COLORS["text_secondary"]
        ).grid(row=0, column=1, sticky="w", padx=3)
        ctk.CTkLabel(
            grid_s, text="Quadros:", font=self.f_small, text_color=COLORS["text_secondary"]
        ).grid(row=0, column=2, sticky="w", padx=3)
        ctk.CTkLabel(
            grid_s, text="Conf. mín.:", font=self.f_small, text_color=COLORS["text_secondary"]
        ).grid(row=0, column=3, sticky="w")

        self.entry_dwell_s = ctk.CTkEntry(
            grid_s, height=28, font=self.f_lbl, fg_color=COLORS["bg_input"], border_color=COLORS["accent_yellow"]
        )
        self.entry_dwell_s.insert(0, f"{self.dwell_time_s:.1f}")
        self.entry_dwell_s.grid(row=1, column=0, sticky="ew", pady=(2, 0))

        self.entry_cooldown_s = ctk.CTkEntry(
            grid_s, height=28, font=self.f_lbl, fg_color=COLORS["bg_input"], border_color=COLORS["border"]
        )
        self.entry_cooldown_s.insert(0, f"{self.cooldown_s:.1f}")
        self.entry_cooldown_s.grid(row=1, column=1, sticky="ew", padx=3, pady=(2, 0))

        self.entry_confirm_frames = ctk.CTkEntry(
            grid_s, height=28, font=self.f_lbl, fg_color=COLORS["bg_input"], border_color=COLORS["border"]
        )
        self.entry_confirm_frames.insert(0, "3")
        self.entry_confirm_frames.grid(row=1, column=2, sticky="ew", padx=3, pady=(2, 0))

        self.entry_min_conf = ctk.CTkEntry(
            grid_s, height=28, font=self.f_lbl, fg_color=COLORS["bg_input"], border_color=COLORS["border"]
        )
        self.entry_min_conf.insert(0, "0.20")
        self.entry_min_conf.grid(row=1, column=3, sticky="ew", pady=(2, 0))

        self.switch_save_prints = ctk.CTkSwitch(
            card_cfg,
            text="Salvar prints PNG em disparos R5 e checkpoints",
            font=self.f_small,
            progress_color=COLORS["accent_green"],
        )
        self.switch_save_prints.select()
        self.switch_save_prints.pack(padx=12, pady=(6, 12), anchor="w")

    # ==================================================================
    # Área Central
    # ==================================================================
    def _build_center_area(self):
        center = ctk.CTkFrame(self, fg_color=COLORS["bg_primary"], corner_radius=0)
        center.grid(row=0, column=1, sticky="nsew", padx=10, pady=10)
        center.grid_columnconfigure(0, weight=1)
        center.grid_rowconfigure(1, weight=1)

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
            text="PRONTO PARA INICIAR ENSAIO ANTI-MIDAS TOUCH (DWELL 1,0 s)",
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
            text="Clique em '📖 Passo a Passo' para revisar o protocolo e inicie o ensaio",
            font=self.f_banner,
            text_color=COLORS["text_primary"],
            anchor="w",
        )
        self.lbl_main_prompt.grid(row=1, column=0, columnspan=2, padx=16, pady=(2, 2), sticky="ew")

        self.lbl_sub_prompt = ctk.CTkLabel(
            self.instruction_card,
            text="Atalhos: [Espaço] Pausar/Retomar  •  [R] Descartar últimos 5s (interrupção)  •  [Esc] Encerrar e salvar",
            font=self.f_sub,
            text_color=COLORS["text_secondary"],
            wraplength=720,
            justify="left",
            anchor="w",
        )
        self.lbl_sub_prompt.grid(row=2, column=0, columnspan=2, padx=16, pady=(0, 6), sticky="ew")

        self.phase_progress = ctk.CTkProgressBar(
            self.instruction_card, height=8, progress_color=COLORS["accent_blue"]
        )
        self.phase_progress.set(0.0)
        self.phase_progress.grid(row=3, column=0, columnspan=2, padx=16, pady=(0, 10), sticky="ew")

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

        ctrl = ctk.CTkFrame(
            center,
            fg_color=COLORS["bg_card"],
            corner_radius=10,
            border_width=1,
            border_color=COLORS["border"],
        )
        ctrl.grid(row=2, column=0, sticky="ew", pady=(8, 0))
        ctrl.grid_columnconfigure(0, weight=2)
        ctrl.grid_columnconfigure((1, 2, 3, 4, 5), weight=0)

        self.btn_start_bench = ctk.CTkButton(
            ctrl,
            text="▶ Iniciar Ensaio Midas Touch",
            height=42,
            font=ctk.CTkFont(family="Segoe UI", size=14, weight="bold"),
            fg_color=COLORS["accent_green"],
            hover_color=COLORS["accent_green_hover"],
            command=self.toggle_start_or_pause_bench,
        )
        self.btn_start_bench.grid(row=0, column=0, padx=(10, 4), pady=8, sticky="ew")

        self.btn_discard_5s = ctk.CTkButton(
            ctrl,
            text="↩ Descartar 5s [R]",
            height=42,
            width=142,
            font=self.f_bold,
            fg_color="#334155",
            hover_color=COLORS["accent_yellow"],
            state="disabled",
            command=self.discard_last_5s,
        )
        self.btn_discard_5s.grid(row=0, column=1, padx=3, pady=8)

        self.btn_stop_bench = ctk.CTkButton(
            ctrl,
            text="⏹ Salvar/Fim [Esc]",
            height=42,
            width=136,
            font=self.f_bold,
            fg_color=COLORS["accent_red"],
            hover_color=COLORS["accent_red_hover"],
            state="disabled",
            command=self.stop_benchmark,
        )
        self.btn_stop_bench.grid(row=0, column=2, padx=3, pady=8)

        self.btn_guide_bottom = ctk.CTkButton(
            ctrl,
            text="📖 Passo a Passo",
            height=42,
            width=120,
            font=self.f_small,
            fg_color="#0F766E",
            hover_color="#0D9488",
            command=self._show_protocol_guide_dialog,
        )
        self.btn_guide_bottom.grid(row=0, column=3, padx=3, pady=8)

        self.btn_mirror = ctk.CTkButton(
            ctrl,
            text="⇄ Espelho: ON",
            height=42,
            width=108,
            font=self.f_small,
            fg_color=COLORS["accent_blue"],
            command=self._toggle_mirror,
        )
        self.btn_mirror.grid(row=0, column=4, padx=3, pady=8)

        self.btn_skel = ctk.CTkButton(
            ctrl,
            text="✋ Esqueleto: ON",
            height=42,
            width=114,
            font=self.f_small,
            fg_color=COLORS["accent_purple"],
            command=self._toggle_skeleton,
        )
        self.btn_skel.grid(row=0, column=5, padx=(3, 10), pady=8)

    # ==================================================================
    # Coluna Direita — Placar dos 5 Regimes de Ablação + Log
    # ==================================================================
    def _build_right_panel(self):
        rp = ctk.CTkFrame(self, fg_color=COLORS["bg_secondary"], corner_radius=0, width=365)
        rp.grid(row=0, column=2, sticky="nsew")
        rp.grid_propagate(False)
        rp.grid_columnconfigure(0, weight=1)
        rp.grid_rowconfigure(3, weight=1)

        ctk.CTkLabel(
            rp, text="📊 Ablação Simultânea (Mesmo Vídeo)", font=self.f_sec
        ).grid(row=0, column=0, padx=14, pady=(14, 6), sticky="w")

        ab_card = ctk.CTkFrame(
            rp, fg_color=COLORS["bg_card"], corner_radius=10, border_width=1, border_color=COLORS["border"]
        )
        ab_card.grid(row=1, column=0, padx=12, pady=4, sticky="ew")
        ab_card.grid_columnconfigure(0, weight=1)
        ab_card.grid_columnconfigure(1, weight=0)

        self.lbl_timer_big = ctk.CTkLabel(
            ab_card, text="Tempo: 00:00 / 15:00", font=self.f_bold, text_color=COLORS["text_primary"]
        )
        self.lbl_timer_big.grid(row=0, column=0, padx=10, pady=(8, 2), sticky="w")

        self.lbl_red_big = ctk.CTkLabel(
            ab_card, text="Redução: —", font=self.f_bold, text_color=COLORS["accent_green"]
        )
        self.lbl_red_big.grid(row=0, column=1, padx=10, pady=(8, 2), sticky="e")

        self.overall_progress = ctk.CTkProgressBar(
            ab_card, height=8, progress_color=COLORS["accent_green"]
        )
        self.overall_progress.set(0.0)
        self.overall_progress.grid(row=1, column=0, columnspan=2, padx=10, pady=(2, 6), sticky="ew")

        self.lbl_denoms = ctk.CTkLabel(
            ab_card,
            text="Quadros: 0  |  Com mão: 0 (0,0%)",
            font=self.f_small,
            text_color=COLORS["text_secondary"],
        )
        self.lbl_denoms.grid(row=2, column=0, columnspan=2, padx=10, pady=(0, 4), sticky="w")

        regime_specs = [
            ("r1", "R1 • 1q bruto (s/ trava):", COLORS["text_muted"]),
            ("r2", "R2 • 3q s/ cooldown:", "#FB923C"),
            ("r3", "R3 • 3q (~0,16s) + CD 1s:", "#FBBF24"),
            ("r4", "R4 • Dwell 0,5s + CD 1s:", "#60A5FA"),
            ("r5", "R5 • Dwell 1,0s + CD (TCC):", COLORS["accent_green"]),
        ]
        self.regime_labels: Dict[str, ctk.CTkLabel] = {}
        self.regime_title_labels: Dict[str, ctk.CTkLabel] = {}
        for r_idx, (key, title, col) in enumerate(regime_specs, start=3):
            tl = ctk.CTkLabel(
                ab_card,
                text=title,
                font=self.f_bold if key == "r5" else self.f_small,
                text_color=col,
            )
            tl.grid(row=r_idx, column=0, padx=10, pady=1, sticky="w")
            val_lbl = ctk.CTkLabel(
                ab_card,
                text="0 (0,00/min)",
                font=self.f_bold if key == "r5" else self.f_small,
                text_color=col,
            )
            val_lbl.grid(row=r_idx, column=1, padx=10, pady=1, sticky="e")
            self.regime_title_labels[key] = tl
            self.regime_labels[key] = val_lbl

        self.lbl_fpr_open = ctk.CTkLabel(
            ab_card,
            text="FPR bruto (c/ mão): 0,00%  |  Inf.: — ms",
            font=self.f_small,
            text_color=COLORS["text_muted"],
        )
        self.lbl_fpr_open.grid(row=8, column=0, columnspan=2, padx=10, pady=(4, 8), sticky="w")

        # Card Disparos por Gesto (R3 vs R5)
        per_card = ctk.CTkFrame(
            rp, fg_color=COLORS["bg_card"], corner_radius=10, border_width=1, border_color=COLORS["border"]
        )
        per_card.grid(row=2, column=0, padx=12, pady=5, sticky="ew")
        per_card.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(
            per_card, text="Por Gesto (3q+CD → Dwell+CD)", font=self.f_bold
        ).grid(row=0, column=0, columnspan=2, padx=10, pady=(8, 4), sticky="w")

        self.per_gesture_labels: Dict[str, ctk.CTkLabel] = {}
        for i, g in enumerate(BENCH_GESTURES, start=1):
            ctk.CTkLabel(
                per_card, text=g["label"], font=self.f_small, text_color=COLORS["text_secondary"]
            ).grid(row=i, column=0, padx=10, pady=2, sticky="w")
            val_lbl = ctk.CTkLabel(
                per_card, text="0 → 0", font=self.f_small, text_color=COLORS["text_muted"]
            )
            val_lbl.grid(row=i, column=1, padx=10, pady=2, sticky="e")
            self.per_gesture_labels[g["label"]] = val_lbl
        ctk.CTkFrame(per_card, fg_color="transparent", height=5).grid(row=6, column=0)

        # Log
        log_frame = ctk.CTkFrame(
            rp, fg_color=COLORS["bg_card"], corner_radius=10, border_width=1, border_color=COLORS["border"]
        )
        log_frame.grid(row=3, column=0, padx=12, pady=(2, 8), sticky="nsew")
        log_frame.grid_columnconfigure(0, weight=1)
        log_frame.grid_rowconfigure(1, weight=1)

        ctk.CTkLabel(log_frame, text="Log de Eventos e Bloqueios", font=self.f_bold).grid(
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
        self.csv_log.tag_config("warn", foreground="#FBBF24")
        self.csv_log.tag_config("err", foreground="#F87171")
        self.csv_log.tag_config("info", foreground="#60A5FA")

        bot_btns = ctk.CTkFrame(rp, fg_color="transparent")
        bot_btns.grid(row=4, column=0, padx=12, pady=(0, 12), sticky="ew")
        bot_btns.grid_columnconfigure((0, 1), weight=1)

        ctk.CTkButton(
            bot_btns,
            text="📂 Abrir Sessão",
            height=32,
            font=self.f_small,
            fg_color="#334155",
            hover_color=COLORS["accent_blue"],
            command=self._open_session_folder,
        ).grid(row=0, column=0, padx=(0, 4), sticky="ew")

        ctk.CTkButton(
            bot_btns,
            text="📑 Relatório Seção 4.3",
            height=32,
            font=self.f_small,
            fg_color="#334155",
            hover_color=COLORS["accent_purple"],
            command=self._show_summary_dialog,
        ).grid(row=0, column=1, padx=(4, 0), sticky="ew")

    # ==================================================================
    # Utilitários e Câmera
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
            initialdir=str(self.bench_dir), title="Escolher pasta base do Benchmark"
        )
        if chosen:
            self.bench_dir = Path(chosen)
            self._ensure_bench_dirs()
            self.lbl_bench_dir.configure(text=f"📁 {self._short_path(self.sessions_midas_dir)}")
            self.bench_dict = self._load_or_init_bench_dict()
            self._rebuild_classifier()
            self._refresh_gesture_cards_ui()

    def _open_bench_folder(self):
        self._ensure_bench_dirs()
        try:
            os.startfile(str(self.sessions_midas_dir))
        except Exception as exc:
            messagebox.showinfo("Pasta Midas Touch", f"Caminho:\n{self.sessions_midas_dir}\n({exc})")

    def _open_session_folder(self):
        target = (
            self.session_dir
            if (self.session_dir and self.session_dir.is_dir())
            else self.sessions_midas_dir
        )
        try:
            os.startfile(str(target))
        except Exception as exc:
            messagebox.showinfo("Pasta da Sessão", f"Caminho:\n{target}\n({exc})")

    def _on_scenario_change(self, val: str):
        key = val.replace("Cenário ", "").strip()
        if key not in SCENARIOS:
            key = "B"
        self.scenario_key = key
        sc = SCENARIOS[key]
        self.scen_legend_box.configure(fg_color=sc["bg"], border_color=sc["color"])
        self.lbl_scen_title.configure(text=sc["name"], text_color=sc["color"])
        self.lbl_scen_desc.configure(text=sc["legend"])

    def _set_duration_preset(self, mins: int):
        if self._bench_running:
            return
        self.entry_duration_min.delete(0, "end")
        self.entry_duration_min.insert(0, str(mins))
        self._planned_duration_s = float(mins) * 60.0
        self._update_scoreboard_ui()

    def _on_tau_slider(self, val):
        if self._bench_running:
            self.slider_tau.set(self.threshold)
            return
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
                text=f"⚠ {done}/5 prontos", text_color=COLORS["accent_yellow"]
            )

    def _show_protocol_guide_dialog(self):
        win = ctk.CTkToplevel(self)
        win.title("Passo a Passo Oficial — Como Realizar o Ensaio de Midas Touch")
        win.geometry("830x630")
        win.transient(self)

        box = ctk.CTkTextbox(win, font=ctk.CTkFont(family="Consolas", size=12), wrap="word")
        box.pack(fill="both", expand=True, padx=14, pady=(14, 8))
        box.insert("1.0", PROTOCOL_GUIDE_TEXT)
        box.configure(state="disabled")

        ctk.CTkButton(
            win,
            text="Entendi — Fechar Guia",
            height=34,
            font=self.f_bold,
            fg_color=COLORS["accent_blue"],
            command=win.destroy,
        ).pack(pady=(0, 12))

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
    # Etapa 1 — Aprendizado / Recalibração dos 5 Gestos
    # ==================================================================
    def start_learn_all(self):
        if self._bench_running:
            messagebox.showwarning("Ensaio ativo", "Encerre o ensaio atual antes de reaprender.")
            return
        if self.stream is None:
            messagebox.showwarning("Sem câmera", "Conecte uma câmera antes de capturar os gestos.")
            return
        self._learn_queue = list(range(len(BENCH_GESTURES)))
        self._begin_next_learn_item()

    def start_learn_single(self, gesture_idx: int):
        if self._bench_running:
            messagebox.showwarning("Ensaio ativo", "Encerre o ensaio atual antes de reaprender.")
            return
        if self.stream is None:
            messagebox.showwarning("Sem câmera", "Conecte uma câmera antes de capturar o gesto.")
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
                text="✓ TEMPLATES ATUALIZADOS", text_color=COLORS["accent_green"]
            )
            self.lbl_main_prompt.configure(
                text="Templates salvos! Pronto para iniciar o ensaio de Midas Touch."
            )
            self.lbl_sub_prompt.configure(
                text="Revise o Passo a Passo se necessário e clique em '▶ Iniciar Ensaio Midas Touch'."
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
                self.phase_progress.set(max(0.0, min(1.0, (3.0 - rem) / 3.0)))
                self.lbl_phase_tag.configure(
                    text=f"🎓 PREPARE O GESTO ({self._learn_current_idx + 1}/5) — Capturando em {rem:.1f}s"
                )
            else:
                self._learn_phase = "COLLECT"
                self._learn_phase_end = now + 2.5
                self._learn_samples = []
                self._learn_handedness = []
                self.lbl_phase_tag.configure(
                    text=f"📸 COLETANDO AMOSTRAS: {g['label']} (mantenha firme!)",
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
                order_idx = {b["code"]: i for i, b in enumerate(BENCH_GESTURES)}
                gests.sort(key=lambda x: order_idx.get(x["gesture_name"], 99))
                self.bench_dict["gestures"] = gests
                self._save_bench_dict()
                self._refresh_gesture_cards_ui()
                self._append_log(f"[TEMPLATE] ✓ {g['label']} salvo ({n_got} amostras)\n", "ok")
                self._begin_next_learn_item()
            elif now >= self._learn_phase_end and n_got < 4:
                self._learn_phase = "COUNTDOWN"
                self._learn_phase_end = now + 2.5
                self.lbl_phase_tag.configure(
                    text=f"⚠ MÃO NÃO DETECTADA — Reposicione para '{g['label']}'",
                    text_color=COLORS["accent_red"],
                )

    # ==================================================================
    # Etapa 2 & 3 — Execução Guiada do Ensaio Anti-Midas Touch
    # ==================================================================
    def _read_and_validate_params(self) -> bool:
        if self._learned_count() < len(BENCH_GESTURES):
            missing = [
                g["label"] for g in BENCH_GESTURES if self._get_learned_entry(g["code"]) is None
            ]
            messagebox.showwarning(
                "Templates Incompletos",
                "Calibre primeiro os 5 gestos do dicionário antes de iniciar o ensaio.\n\n"
                f"Faltando: {', '.join(missing)}",
            )
            return False

        if self.stream is None:
            messagebox.showwarning("Sem Câmera", "Conecte uma câmera ativa para realizar o ensaio.")
            return False

        try:
            dur_min = float(self.entry_duration_min.get().strip().replace(",", "."))
            if dur_min < 0.2 or dur_min > 180.0:
                raise ValueError
            self._planned_duration_s = dur_min * 60.0
        except ValueError:
            messagebox.showwarning(
                "Duração Inválida", "Informe a duração em minutos (ex.: 15 para o protocolo oficial)."
            )
            return False

        try:
            dw = float(self.entry_dwell_s.get().strip().replace(",", "."))
            cd = float(self.entry_cooldown_s.get().strip().replace(",", "."))
            cf = int(self.entry_confirm_frames.get().strip())
            mc = float(self.entry_min_conf.get().strip().replace(",", "."))
            self.dwell_time_s = max(0.0, min(10.0, dw))
            self.cooldown_s = max(0.1, min(10.0, cd))
            self.confirmation_frames = max(1, min(30, cf))
            self.min_confidence = max(0.0, min(0.95, mc))
        except ValueError:
            messagebox.showwarning(
                "Parâmetros Inválidos",
                "Verifique Dwell (s), Cooldown (s), Quadros e Confiança mínima.",
            )
            return False

        self._save_prints = bool(self.switch_save_prints.get() == 1)
        return True

    def toggle_start_or_pause_bench(self):
        if not self._bench_running:
            self.start_benchmark()
            return

        self._bench_paused = not self._bench_paused
        self._last_tick_pc = time.perf_counter()
        if self._bench_paused:
            self.btn_start_bench.configure(
                text="▶ Retomar Ensaio [Espaço]", fg_color=COLORS["accent_green"]
            )
            self.instruction_card.configure(border_color=COLORS["accent_yellow"])
            self.lbl_phase_tag.configure(
                text=f"⏸ ENSAIO PAUSADO EM {format_mmss(self._active_elapsed_s)} — Pressione Espaço para retomar",
                text_color=COLORS["accent_yellow"],
            )
            self._append_log(
                f"[PAUSA] Cronômetro congelado em {format_mmss(self._active_elapsed_s)}\n", "warn"
            )
        else:
            self.btn_start_bench.configure(
                text="⏸ Pausar [Espaço]", fg_color=COLORS["accent_yellow"]
            )
            self._append_log(
                f"[RETOMADA] Ensaio retomado em {format_mmss(self._active_elapsed_s)}\n", "info"
            )

    def start_benchmark(self):
        if self._learn_active:
            messagebox.showwarning("Aprendizado ativo", "Aguarde concluir a captura dos templates.")
            return
        if not self._read_and_validate_params():
            return

        self._rebuild_classifier()
        operator = self.entry_operator.get().strip() or "Autor"
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        folder_name = f"Midas_Cen{self.scenario_key}_{safe_slug(operator)}_{stamp}"

        self.session_dir = self.sessions_midas_dir / folder_name
        self.prints_dir = self.session_dir / "prints"
        self.prints_dir.mkdir(parents=True, exist_ok=True)
        self.events_csv_path = self.session_dir / f"eventos_midas_Cen{self.scenario_key}_{stamp}.csv"

        (self.session_dir / "templates_usados.json").write_text(
            json.dumps(self.bench_dict, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        with self.events_csv_path.open("w", encoding="utf-8", newline="") as fh:
            csv.DictWriter(fh, fieldnames=EVENT_CSV_COLUMNS).writeheader()

        mode_key = PROTOCOL_MODES.get(self.combo_protocol.get(), "guided_4")
        self._phases = build_phase_schedule(self._planned_duration_s, mode_key)
        self._phase_checkpoints_saved = set()
        self._active_elapsed_s = 0.0
        self._last_tick_pc = time.perf_counter()
        self._last_flush_pc = time.perf_counter()
        self._current_logged_phase: Optional[str] = None
        self._alert_until_pc = 0.0
        self._alert_label = None

        self.frame_samples = []
        self.prints_by_elapsed = {}
        self._live_frames_hand = 0
        self._init_live_trackers()
        self.regime_title_labels["r5"].configure(
            text=f"R5 • Dwell {self.dwell_time_s:.1f}s + CD (TCC):"
        )

        self._bench_running = True
        self._bench_paused = False

        self.csv_log.configure(state="normal")
        self.csv_log.delete("1.0", "end")
        self.csv_log.configure(state="disabled")
        self._append_log(
            f"=== Início Midas Touch: {SCENARIOS[self.scenario_key]['badge']} | "
            f"Duração={format_mmss(self._planned_duration_s)} | τ={self.threshold:.2f} | "
            f"Dwell={self.dwell_time_s:.1f}s + CD={self.cooldown_s:.1f}s ===\n",
            "info",
        )

        self.btn_start_bench.configure(
            text="⏸ Pausar [Espaço]", fg_color=COLORS["accent_yellow"], hover_color="#D97706"
        )
        self.btn_stop_bench.configure(state="normal")
        self.btn_discard_5s.configure(state="normal")
        self._set_config_widgets_state("disabled")
        self._update_scoreboard_ui()

    def _set_config_widgets_state(self, state: str):
        for w in (
            self.btn_learn_all,
            self.entry_operator,
            self.entry_duration_min,
            self.combo_protocol,
            self.entry_dwell_s,
            self.entry_cooldown_s,
            self.entry_confirm_frames,
            self.entry_min_conf,
        ):
            w.configure(state=state)
        for gw in self.gesture_row_widgets:
            gw["btn"].configure(state=state)

    def _get_phase_at(self, elapsed_s: float) -> Dict[str, object]:
        for ph in self._phases:
            if elapsed_s < float(ph["end_s"]):
                return ph
        return self._phases[-1]

    def _step_midas_state(
        self,
        now_pc: float,
        hands: List[dict],
        detail: Optional[dict],
        infer_ms: float,
        classify_ms: float,
        pipeline_ms: float,
    ):
        if not self._bench_running or self._bench_paused:
            return

        if self._last_tick_pc is None:
            self._last_tick_pc = now_pc
        dt_s = min(0.25, max(0.001, now_pc - self._last_tick_pc))
        self._last_tick_pc = now_pc
        self._active_elapsed_s += dt_s

        ph = self._get_phase_at(self._active_elapsed_s)
        pcode = str(ph["code"])
        if pcode != self._current_logged_phase:
            self._current_logged_phase = pcode
            self._append_log(
                f"[{format_mmss(self._active_elapsed_s)}] ▶ {ph['title']}\n", "info"
            )

        p_start = float(ph["start_s"])
        p_dur = max(0.1, float(ph["duration_s"]))
        p_rem = max(0.0, float(ph["end_s"]) - self._active_elapsed_s)
        p_prog = max(0.0, min(1.0, (self._active_elapsed_s - p_start) / p_dur))

        had_hand = bool(hands)
        closest_code = ""
        closest_label = ""
        best_dist = float("inf")
        matched_code: Optional[str] = None
        matched_label: Optional[str] = None
        conf_val = 0.0

        if had_hand:
            self._live_frames_hand += 1
            if detail and detail.get("closest"):
                cl = detail["closest"]
                closest_code = str(cl.get("gesture_name", ""))
                closest_label = str(cl.get("label", ""))
                best_dist = float(detail.get("best_distance", float("inf")))
                conf_val = float(cl.get("confidence", 0.0))
                if detail.get("match") is not None:
                    matched_code = closest_code
                    matched_label = closest_label

        smp = FrameSample(
            elapsed_s=self._active_elapsed_s,
            dt_s=dt_s,
            phase_code=pcode,
            phase_title=str(ph["short"]),
            had_hand=had_hand,
            closest_code=closest_code,
            closest_label=closest_label,
            best_distance=best_dist,
            infer_ms=infer_ms,
            classify_ms=classify_ms,
            pipeline_ms=pipeline_ms,
            wall_iso=datetime.now().isoformat(timespec="milliseconds"),
        )
        self.frame_samples.append(smp)

        self._r1.step(matched_code, matched_label, self._active_elapsed_s)
        self._r2.step(matched_code, matched_label, self._active_elapsed_s)
        d3, _ = self._r3.step(matched_code, matched_label, self._active_elapsed_s)
        self._r4.step(matched_code, matched_label, self._active_elapsed_s)
        d5, _ = self._r5.step(matched_code, matched_label, self._active_elapsed_s)

        if d5 and matched_label:
            self._alert_label = matched_label
            self._alert_until_pc = now_pc + 1.25
            self.instruction_card.configure(border_color=COLORS["accent_red"])
            self.lbl_phase_tag.configure(
                text=f"⚠ DISPARO R5 (Dwell {self.dwell_time_s:.1f}s + CD) — #{self._r5.dispatch_count}",
                text_color=COLORS["accent_red"],
            )
            self.lbl_main_prompt.configure(
                text=f"⚠ Acionamento involuntário mesmo c/ Dwell: {matched_label} (E = {best_dist:.3f})",
                text_color=COLORS["accent_red"],
            )
            self._render_to_video_widget(self._latest_drawn_bgr, infer_ms)

            if self._save_prints and self.prints_dir is not None and self._r5.dispatch_count <= 60:
                fname = (
                    f"TRIGGER_R5_{self._r5.dispatch_count:03d}_"
                    f"t{int(self._active_elapsed_s):04d}s_{safe_slug(matched_label)}.png"
                )
                self._save_interface_screenshot(self.prints_dir / fname)
                self.prints_by_elapsed[round(self._active_elapsed_s, 3)] = f"prints/{fname}"

            self._append_log(
                f"[{format_mmss(self._active_elapsed_s)}] ✗ DISPARO R5 ({self.dwell_time_s:.1f}s): "
                f"{matched_label:<20} E={best_dist:.3f}\n",
                "err",
            )
        elif d3 and matched_label and not d5:
            # Mostra ao vivo exatamente a passagem rápida que dispararia sem o Dwell Time!
            self._append_log(
                f"[{format_mmss(self._active_elapsed_s)}] 🛡 Barrado p/ Dwell {self.dwell_time_s:.1f}s "
                f"(teria disparado c/ 3q): {matched_label}\n",
                "warn",
            )

        if now_pc >= self._alert_until_pc:
            self._alert_label = None
            self.instruction_card.configure(border_color=str(ph["color"]))
            self.lbl_phase_tag.configure(
                text=f"{ph['title']}  —  Restam {format_mmss(p_rem)} nesta fase",
                text_color=str(ph["color"]),
            )
            self.lbl_main_prompt.configure(
                text=str(ph["instruction"]),
                text_color=COLORS["text_primary"],
            )
            self.phase_progress.configure(progress_color=str(ph["color"]))
        self.phase_progress.set(p_prog)

        if (
            self._save_prints
            and self.prints_dir is not None
            and pcode not in self._phase_checkpoints_saved
            and p_prog >= 0.50
        ):
            self._phase_checkpoints_saved.add(pcode)
            cp_name = f"CHECKPOINT_{pcode}_t{int(self._active_elapsed_s):04d}s.png"
            self._render_to_video_widget(self._latest_drawn_bgr, infer_ms)
            self._save_interface_screenshot(self.prints_dir / cp_name)
            self._append_log(
                f"[{format_mmss(self._active_elapsed_s)}] 📸 Checkpoint visual salvo ({pcode})\n",
                "ok",
            )

        if len(self.frame_samples) % 6 == 0 or d3 or d5:
            self._update_scoreboard_ui()
        if d5 or (now_pc - self._last_flush_pc) >= 5.0:
            self._last_flush_pc = now_pc
            self._flush_all_outputs()

        if self._active_elapsed_s >= self._planned_duration_s:
            self._finish_benchmark_complete()

    def discard_last_5s(self):
        if not self._bench_running or not self.frame_samples:
            return
        cutoff = max(0.0, self._active_elapsed_s - 5.0)
        removed_prints = [k for k in list(self.prints_by_elapsed.keys()) if k > cutoff]
        for k in removed_prints:
            rel_p = self.prints_by_elapsed.pop(k, "")
            if rel_p and self.session_dir is not None:
                fp = self.session_dir / rel_p
                if fp.is_file():
                    try:
                        fp.unlink()
                    except Exception:
                        pass

        self.frame_samples = [s for s in self.frame_samples if s.elapsed_s <= cutoff]
        self._active_elapsed_s = self.frame_samples[-1].elapsed_s if self.frame_samples else 0.0
        self._last_tick_pc = time.perf_counter()
        self._alert_until_pc = 0.0
        self._alert_label = None
        self._rebuild_live_trackers_from_samples()
        self._flush_all_outputs()
        self._update_scoreboard_ui()
        self._append_log(
            f"[DESCARTE 5s] Retornando para {format_mmss(self._active_elapsed_s)} e recalculando regimes\n",
            "warn",
        )

    def _rebuild_live_trackers_from_samples(self):
        self._init_live_trackers()
        self._live_frames_hand = 0
        for smp in self.frame_samples:
            mc, ml = None, None
            if smp.had_hand:
                self._live_frames_hand += 1
                if math.isfinite(smp.best_distance) and smp.closest_code:
                    c_v = distance_to_confidence(smp.best_distance, self.threshold)
                    if smp.best_distance < self.threshold and c_v >= self.min_confidence:
                        mc, ml = smp.closest_code, smp.closest_label
            self._r1.step(mc, ml, smp.elapsed_s)
            self._r2.step(mc, ml, smp.elapsed_s)
            self._r3.step(mc, ml, smp.elapsed_s)
            self._r4.step(mc, ml, smp.elapsed_s)
            self._r5.step(mc, ml, smp.elapsed_s)

    def _save_interface_screenshot(self, out_path: Path):
        self.update_idletasks()
        try:
            if self.state() != "iconic":
                hwnd = self.winfo_id()
                rect = wintypes.RECT()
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
        if self.last_annotated_pil is not None:
            self.last_annotated_pil.save(out_path, format="PNG")

    def _flush_all_outputs(self) -> Optional[dict]:
        if self.session_dir is None or self.events_csv_path is None:
            return None

        summary, event_rows, phase_rows, dwell_rows, tau_rows = evaluate_midas_samples(
            samples=self.frame_samples,
            threshold_tau=self.threshold,
            min_confidence=self.min_confidence,
            confirmation_frames=self.confirmation_frames,
            dwell_time_s=self.dwell_time_s,
            cooldown_s=self.cooldown_s,
            phases=self._phases,
            scenario_key=self.scenario_key,
            operator=self.entry_operator.get().strip() or "Autor",
            planned_duration_s=self._planned_duration_s,
            existing_prints_by_elapsed=self.prints_by_elapsed,
        )

        with self.events_csv_path.open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=EVENT_CSV_COLUMNS)
            w.writeheader()
            w.writerows(event_rows)

        with (self.session_dir / "telemetria_fases.csv").open(
            "w", encoding="utf-8", newline=""
        ) as fh:
            w = csv.DictWriter(fh, fieldnames=PHASE_CSV_COLUMNS)
            w.writeheader()
            w.writerows(phase_rows)

        if dwell_rows:
            with (self.session_dir / "sensibilidade_dwell_midas.csv").open(
                "w", encoding="utf-8", newline=""
            ) as fh:
                w = csv.DictWriter(fh, fieldnames=list(dwell_rows[0].keys()))
                w.writeheader()
                w.writerows(dwell_rows)

        if tau_rows:
            with (self.session_dir / "sensibilidade_tau_midas.csv").open(
                "w", encoding="utf-8", newline=""
            ) as fh:
                w = csv.DictWriter(fh, fieldnames=list(tau_rows[0].keys()))
                w.writeheader()
                w.writerows(tau_rows)

        (self.session_dir / "resumo_midas.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (self.session_dir / "resumo_midas.txt").write_text(
            self._format_summary_text(summary), encoding="utf-8"
        )
        return summary

    def stop_benchmark(self):
        if not self._bench_running:
            return
        self._bench_running = False
        self._bench_paused = False
        self._alert_label = None
        self._set_config_widgets_state("normal")
        self.btn_start_bench.configure(
            text="▶ Iniciar Ensaio Midas Touch",
            fg_color=COLORS["accent_green"],
            hover_color=COLORS["accent_green_hover"],
        )
        self.btn_stop_bench.configure(state="disabled")
        self.btn_discard_5s.configure(state="disabled")

        summary = self._flush_all_outputs()
        self._update_scoreboard_ui()

        dur_str = format_mmss(self._active_elapsed_s)
        r3_n = summary["ablacao_salvaguardas"]["R3_estabilizacao_3q_com_cooldown"]["disparos"] if summary else 0
        r5_n = summary["ablacao_salvaguardas"]["R5_completo_dwell_com_cooldown"]["disparos"] if summary else 0
        self.instruction_card.configure(border_color=COLORS["border_active"])
        self.lbl_phase_tag.configure(
            text=f"⏹ SESSÃO ENCERRADA E SALVA ({dur_str} decorridos)",
            text_color=COLORS["accent_blue"],
        )
        self.lbl_main_prompt.configure(
            text=f"3q+CD: {r3_n} disparos  →  Dwell {self.dwell_time_s:.1f}s+CD: {r5_n} disparos (Salvo!)",
            text_color=COLORS["text_primary"],
        )
        self._append_log(f"=== Sessão encerrada em {dur_str} (arquivos gravados) ===\n", "info")

    def _finish_benchmark_complete(self):
        self._bench_running = False
        self._bench_paused = False
        self._alert_label = None
        self._set_config_widgets_state("normal")
        self.btn_start_bench.configure(
            text="▶ Iniciar Novo Ensaio",
            fg_color=COLORS["accent_green"],
            hover_color=COLORS["accent_green_hover"],
        )
        self.btn_stop_bench.configure(state="disabled")
        self.btn_discard_5s.configure(state="disabled")

        summary = self._flush_all_outputs()
        self._update_scoreboard_ui()

        if summary:
            ab = summary["ablacao_salvaguardas"]
            r3_d = ab["R3_estabilizacao_3q_com_cooldown"]["disparos"]
            r5_d = ab["R5_completo_dwell_com_cooldown"]["disparos"]
            r5_pm = ab["R5_completo_dwell_com_cooldown"]["disparos_por_min"]
            self.instruction_card.configure(border_color=COLORS["accent_green"])
            self.lbl_phase_tag.configure(
                text=f"🏁 ENSAIO DE CONJUNTO ABERTO CONCLUÍDO — {SCENARIOS[self.scenario_key]['badge']}",
                text_color=COLORS["accent_green"],
            )
            self.lbl_main_prompt.configure(
                text=f"3q+CD: {r3_d} disparos  →  Completo (Dwell {self.dwell_time_s:.1f}s+CD): {r5_d} ({r5_pm:.2f}/min)",
                text_color=COLORS["accent_green"],
            )
            self.lbl_sub_prompt.configure(text=f"Logs auditáveis salvos em: {self.session_dir}")
        self._append_log("=== ENSAIO 100% CONCLUÍDO! ===\n", "ok")
        self._show_summary_dialog()

    def _update_scoreboard_ui(self):
        tot_q = len(self.frame_samples)
        hand_q = self._live_frames_hand
        hand_pct = (hand_q / tot_q * 100.0) if tot_q > 0 else 0.0
        el = self._active_elapsed_s
        pl = max(1.0, self._planned_duration_s)
        mins = el / 60.0 if el > 0 else 0.0

        def _pm(n: int) -> str:
            return f"{(n / mins):.2f}/min" if mins >= (1.0 / 60.0) else "—"

        self.lbl_timer_big.configure(text=f"Tempo: {format_mmss(el)} / {format_mmss(pl)}")
        self.overall_progress.set(max(0.0, min(1.0, el / pl)) if tot_q > 0 else 0.0)
        self.lbl_denoms.configure(
            text=f"Quadros: {tot_q}  |  Com mão: {hand_q} ({hand_pct:.1f}%)"
        )

        self.regime_labels["r1"].configure(
            text=f"{self._r1.dispatch_count}q / {self._r1.episode_count}ep"
        )
        self.regime_labels["r2"].configure(
            text=f"{self._r2.dispatch_count} ({_pm(self._r2.dispatch_count)})"
        )
        self.regime_labels["r3"].configure(
            text=f"{self._r3.dispatch_count} ({_pm(self._r3.dispatch_count)})"
        )
        self.regime_labels["r4"].configure(
            text=f"{self._r4.dispatch_count} ({_pm(self._r4.dispatch_count)})"
        )
        self.regime_labels["r5"].configure(
            text=f"{self._r5.dispatch_count} ({_pm(self._r5.dispatch_count)})"
        )

        if self._r3.dispatch_count > 0:
            red = (1.0 - self._r5.dispatch_count / self._r3.dispatch_count) * 100.0
            self.lbl_red_big.configure(text=f"vs 3q+CD: -{red:.0f}%")
        elif self._r1.dispatch_count > 0:
            red = (1.0 - self._r5.dispatch_count / self._r1.dispatch_count) * 100.0
            self.lbl_red_big.configure(text=f"Red.: {red:.1f}%")
        else:
            self.lbl_red_big.configure(text="Redução: —")

        fpr_b = (self._r1.dispatch_count / hand_q * 100.0) if hand_q > 0 else 0.0
        inf_s = (
            f"{statistics.mean(s.infer_ms for s in self.frame_samples[-60:]):.1f} ms"
            if self.frame_samples
            else "— ms"
        )
        self.lbl_fpr_open.configure(
            text=f"FPR bruto (c/ mão): {fpr_b:.2f}%  |  Inf.: {inf_s}"
        )

        for g in BENCH_GESTURES:
            lbl = g["label"]
            c3 = self._r3.per_gesture_dispatches[lbl]
            c5 = self._r5.per_gesture_dispatches[lbl]
            col = (
                COLORS["accent_red"]
                if c5 > 0
                else (COLORS["accent_yellow"] if c3 > 0 else COLORS["text_muted"])
            )
            self.per_gesture_labels[lbl].configure(text=f"{c3} → {c5}", text_color=col)

    def _append_log(self, msg: str, tag: str = "info"):
        self.csv_log.configure(state="normal")
        self.csv_log.insert("end", msg, tag)
        self.csv_log.see("end")
        self.csv_log.configure(state="disabled")

    def _format_summary_text(self, summary: dict) -> str:
        p = summary["parametros"]
        d = summary["denominadores"]
        ab = summary["ablacao_salvaguardas"]
        r1 = ab["R1_bruto_1q_sem_cooldown"]
        r2 = ab["R2_estabilizacao_3q_sem_cooldown"]
        r3 = ab["R3_estabilizacao_3q_com_cooldown"]
        r4 = ab["R4_dwell_05s_com_cooldown"]
        r5 = ab["R5_completo_dwell_com_cooldown"]
        inf = summary["latencia_inferencia"]
        pip = summary["latencia_pipeline_quadro"]

        lines = [
            f"RELATÓRIO DE CONJUNTO ABERTO (MIDAS TOUCH) — {summary['cenario_nome']}",
            f"Operador: {summary['operador']} | τ = {p['threshold_tau']:.2f} | Conf >= {p['min_confidence']:.2f} | "
            f"Dwell = {p['dwell_time_s']:.1f} s ({p['confirmation_frames']}q) | Cooldown = {p['cooldown_s']:.1f} s",
            "=" * 90,
            "1. DENOMINADORES DE AMOSTRAGEM (AUDITORIA DE QUADROS):",
            f"   • Duração efetiva monitorada : {d['duracao_efetiva_s']:.1f} s ({d['duracao_efetiva_min']:.2f} min) "
            f"| FPS efetivo médio: {d['fps_efetivo_medio']:.2f}",
            f"   • Quadros totais avaliados   : {d['quadros_totais']} quadros",
            f"   • Quadros com mão detectada  : {d['quadros_com_mao']} quadros ({d['presenca_mao_pct']:.2f}% do tempo)",
            f"   • Latência MediaPipe / Pipe  : {inf['mean_ms']:.2f} ms (p95 {inf['p95_ms']:.2f} ms) / "
            f"{pip['mean_ms']:.2f} ms (p95 {pip['p95_ms']:.2f} ms)",
            "-" * 90,
            "2. ABLAÇÃO SIMULTÂNEA DAS SALVAGUARDAS TEMPORAIS (SOBRE OS MESMOS QUADROS):",
            f"   • R1 — Sem trava temporal (1q, 0,0s, s/ CD)      : {r1['disparos_quadros']:>5} quadros "
            f"({r1['disparos_por_min']:.2f}/min) | {r1['episodios_entrada']} episódios | "
            f"FPR_mão = {r1['fpr_sobre_quadros_mao_pct']:.3f}%",
            f"   • R2 — Estabilização curta ({p['confirmation_frames']}q, s/ cooldown)     : {r2['disparos']:>5} disparos "
            f"({r2['disparos_por_min']:.2f}/min) | {r2['episodios_3q']} episódios",
            f"   • R3 — Estabilização curta ({p['confirmation_frames']}q + CD {p['cooldown_s']:.1f} s)        : {r3['disparos']:>5} disparos "
            f"({r3['disparos_por_min']:.2f}/min)",
            f"   • R4 — Dwell Moderado (0,5 s + {p['confirmation_frames']}q + CD {p['cooldown_s']:.1f} s)     : {r4['disparos']:>5} disparos "
            f"({r4['disparos_por_min']:.2f}/min) | Redução vs R3: {r4['reducao_vs_R3_3q_cd_pct']:.2f}%",
            f"   • R5 — Pipeline Completo (Dwell {p['dwell_time_s']:.1f} s + CD {p['cooldown_s']:.1f} s)  : {r5['disparos']:>5} disparos "
            f"({r5['disparos_por_min']:.3f}/min) | Redução vs R2: {r5['reducao_vs_R2_3q_sem_cd_pct']:.2f}% | "
            f"vs R3: {r5['reducao_vs_R3_3q_cd_pct']:.2f}%",
            "-" * 90,
            "3. DISTRIBUIÇÃO POR FASE DE ATIVIDADE COTIDIANA:",
        ]
        for ph in summary["por_fase"]:
            lines.append(
                f"   • {ph['fase_nome']:<28} | {ph['duracao_s']:>6.1f}s | Mão={ph['quadros_com_mao']:>5}/{ph['quadros_totais']:<5} "
                f"({ph['presenca_mao_pct']:>5.1f}%) | R2(3q)={ph['R2_disparos_3q_sem_cd']:>4} | "
                f"R3(3q+CD)={ph['R3_disparos_3q_cd']:>3} | R4(0,5s)={ph['R4_disparos_dwell05_cd']:>2} | "
                f"R5({p['dwell_time_s']:.1f}s+CD)={ph['R5_disparos_completo_dwell_cd']:>2}"
            )
        lines.append("-" * 90)
        lines.append("4. FALSOS DISPAROS POR GESTO DO DICIONÁRIO:")
        for lbl, pg in summary["por_gesto"].items():
            lines.append(
                f"   • {lbl:<25} | R1(1q)={pg['R1_quadros_1q_bruto']:>4} | "
                f"R2(3q s/CD)={pg['R2_disparos_3q_sem_cd']:>4} | R3(3q+CD)={pg['R3_disparos_3q_cd']:>3} | "
                f"R4(0,5s)={pg['R4_disparos_dwell05_cd']:>2} | R5({p['dwell_time_s']:.1f}s+CD)={pg['R5_disparos_completo_dwell_cd']:>2}"
            )
        lines.append("-" * 90)
        lines.append("5. CURVA DE SENSIBILIDADE DO DWELL TIME (MESMO VÍDEO):")
        for dr in summary["sensibilidade_dwell"]:
            lines.append(
                f"   • Dwell = {dr['dwell_time_s']:>4.2f} s | Sem CD={dr['disparos_sem_cooldown']:>5} | "
                f"Com CD ({p['cooldown_s']:.1f}s)={dr['disparos_com_cooldown']:>4} "
                f"({dr['disparos_por_min_com_cooldown']:.3f}/min) | Redução vs 3q+CD: {dr['reducao_vs_3q_cd_pct']:.2f}%"
            )
        lines.append("-" * 90)
        lines.append("6. CURVA DE SENSIBILIDADE DO LIMIAR τ (MESMO VÍDEO):")
        for tr in summary["sensibilidade_tau"]:
            lines.append(
                f"   • τ = {tr['limiar_tau']:.2f} | FPR_mão={tr['FPR_aberto_bruto_mao_pct']:>6.3f}% | "
                f"R3(3q+CD)={tr['R3_disparos_3q_cd']:>4} | R4(0,5s)={tr['R4_disparos_dwell05_cd']:>3} | "
                f"R5({p['dwell_time_s']:.1f}s+CD)={tr['R5_disparos_completo_dwell_cd']:>3} ({tr['R5_disparos_por_min']:.3f}/min)"
            )
        lines.append("=" * 90)
        if self.session_dir:
            lines.append(f"Pasta da sessão: {self.session_dir}")
        return "\n".join(lines)

    def _show_summary_dialog(self):
        if not self.frame_samples:
            messagebox.showinfo("Sem Dados", "Nenhum quadro registrado em sessão ainda.")
            return
        summary = self._flush_all_outputs()
        if summary is None:
            summary, _, _, _, _ = evaluate_midas_samples(
                self.frame_samples,
                self.threshold,
                self.min_confidence,
                self.confirmation_frames,
                self.dwell_time_s,
                self.cooldown_s,
                self._phases,
                self.scenario_key,
                self.entry_operator.get().strip() or "Autor",
                self._planned_duration_s,
            )

        win = ctk.CTkToplevel(self)
        win.title("Relatório de Conjunto Aberto e Ablação de Dwell Time (Seção 4.3)")
        win.geometry("900x600")
        win.transient(self)

        box = ctk.CTkTextbox(win, font=ctk.CTkFont(family="Consolas", size=12), wrap="none")
        box.pack(fill="both", expand=True, padx=14, pady=14)
        box.insert("1.0", self._format_summary_text(summary))
        box.configure(state="disabled")

    def _render_to_video_widget(self, drawn_bgr: np.ndarray, infer_ms: float):
        had_hand = bool(self.last_hands)
        closest_lbl = ""
        dist_e: Optional[float] = None
        conf_v: Optional[float] = None

        if self.last_detail and self.last_detail.get("closest"):
            c = self.last_detail["closest"]
            closest_lbl = c.get("label", "")
            dist_e = float(self.last_detail.get("best_distance", float("inf")))
            conf_v = float(c.get("confidence", 0.0))

        dw_held, _ = self._r5.current_dwell_progress(self._active_elapsed_s)

        annotated_pil = render_annotated_midas_frame(
            frame_bgr=drawn_bgr,
            scenario_key=self.scenario_key,
            header_title=self.lbl_phase_tag.cget("text")
            if self._bench_running
            else self.lbl_main_prompt.cget("text"),
            header_sub=self.lbl_sub_prompt.cget("text"),
            elapsed_s=self._active_elapsed_s if self._bench_running else 0.0,
            planned_s=self._planned_duration_s if self._bench_running else 0.0,
            had_hand=had_hand,
            closest_label=closest_lbl,
            distance_e=dist_e,
            threshold_tau=self.threshold,
            confidence=conf_v,
            inference_ms=infer_ms,
            r3_count=self._r3.dispatch_count,
            r5_count=self._r5.dispatch_count,
            dwell_held_s=dw_held if self._bench_running else 0.0,
            dwell_req_s=self.dwell_time_s,
            trigger_alert_label=self._alert_label if self._bench_running else None,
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
                    cam_name = next(
                        (item[1] for item in self.camera_list if item[0] == cam_idx), None
                    )
                    self.current_camera_index = None
                    if cam_name:
                        self.after(
                            CAMERA_RECONNECT_DELAY, lambda: self.on_camera_select(cam_name)
                        )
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
                        self._step_midas_state(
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

    def _is_typing_in_entry(self) -> bool:
        focused = self.focus_get()
        return focused is not None and "entry" in str(type(focused)).lower()

    def _on_key_space(self, _event):
        if self._bench_running and not self._is_typing_in_entry():
            self.toggle_start_or_pause_bench()

    def _on_key_discard_5s(self, _event):
        if self._bench_running and not self._is_typing_in_entry():
            self.discard_last_5s()

    def _on_key_escape(self, _event):
        if self._bench_running:
            self.stop_benchmark()
        elif self._learn_active:
            self._learn_active = False
            self._learn_queue = []
            self.lbl_phase_tag.configure(
                text="APRENDIZADO CANCELADO", text_color=COLORS["accent_yellow"]
            )

    def on_closing(self):
        if self._bench_running:
            self._flush_all_outputs()
        self._bench_running = False
        self._learn_active = False
        if self.stream is not None:
            self.stream.release()
            self.stream = None
        if self.recognizer is not None:
            self.recognizer.release()
        self.destroy()


if __name__ == "__main__":
    app = MidasBenchmarkApp()
    app.mainloop()
