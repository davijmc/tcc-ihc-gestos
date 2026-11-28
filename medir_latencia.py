#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Instrumentação curta de latência do pipeline de reconhecimento de gestos.

Propósito
---------
Medir o tempo real de cada estágio do fluxo que roda no sistema (captura,
espelhamento, MediaPipe Tasks em modo IMAGE, normalização geométrica e
classificação híbrida RMSE+cosseno). O DTW não é medido quando o dicionário
não possui sequência temporal.

Como usar (Windows, com o venv do projeto):

    .\\.venv\\Scripts\\python.exe tcc-ihc-gestos\\medir_latencia.py --frames 300 --csv latencia_ensaios.csv

Ou dentro de tcc-ihc-gestos/:

    ..\\.venv\\Scripts\\python.exe medir_latencia.py --dict "V1 - slides" --frames 300 --preview

Opcional: --dict CAMINHO_OU_NOME  usa um dicionário real (nome em dicionarios/,
pasta do dicionário, meta.json ou capture_XXXX.json). Sem --dict, usa 5 gestos
sintéticos apenas para cronometrar o cálculo do classificador.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENCV_LOG_LEVEL", "FATAL")
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")

import argparse
import csv
import json
import platform
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

try:
    import cv2
    import mediapipe as mp
    import numpy as np
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
except ModuleNotFoundError as exc:
    venv_py = SCRIPT_DIR.parent / ".venv" / "Scripts" / "python.exe"
    hint = f' Use o venv do projeto: "{venv_py}" "{Path(__file__).resolve()}"' if venv_py.exists() else ""
    print(f"Dependência ausente ({exc.name}).{hint}", file=sys.stderr)
    raise SystemExit(1) from exc

import dictionary_manager as dm
from gesture_classifier import DEFAULT_THRESHOLD, MODE_STRICT, GestureClassifier
from gesture_recognition import (
    HandGestureRecognizer,
    ensure_hand_landmarker_model,
    normalize_landmarks,
)


def _try_open_camera(index: int, backend_name: str, backend: int, width: int, height: int):
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        cap.release()
        return None
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    for _ in range(3):
        ok, frame = cap.read()
        if ok and frame is not None and frame.size > 0:
            return cap, index, backend_name
    cap.release()
    return None


def open_camera(camera: str | int, width: int, height: int):
    """Abre a câmera especificada ou seleciona a primeira câmera física via DirectShow."""
    backends = [
        ("DSHOW", getattr(cv2, "CAP_DSHOW", 700)),
        ("MSMF", getattr(cv2, "CAP_MSMF", 1400)),
        ("ANY", getattr(cv2, "CAP_ANY", 0)),
    ]
    if str(camera).strip().lower() == "auto":
        # Prioriza DirectShow em 0..4 (mesmo padrão de app.py), evitando câmeras virtuais
        # somente-MSMF (ex.: DroidCam) antes da câmera integrada.
        for backend_name, backend in backends:
            for idx in range(5):
                opened = _try_open_camera(idx, backend_name, backend, width, height)
                if opened is not None:
                    return opened
        raise RuntimeError("Nenhuma câmera funcional encontrada (índices 0 a 4).")

    try:
        index = int(camera)
    except ValueError as exc:
        raise ValueError(f"--camera inválido: '{camera}'. Use um número (ex.: 0, 1) ou 'auto'.") from exc

    for backend_name, backend in backends:
        opened = _try_open_camera(index, backend_name, backend, width, height)
        if opened is not None:
            return opened
    raise RuntimeError(f"Não foi possível abrir a câmera {index}.")


def load_landmarker(model_path: Path):
    options = mp_vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=mp_vision.RunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return mp_vision.HandLandmarker.create_from_options(options)


def resolve_dict_source(dict_arg: str) -> Path:
    """Resolve caminho de meta.json, pasta de dicionário, captura JSON ou nome salvo."""
    raw = Path(dict_arg)
    candidates = [
        raw,
        SCRIPT_DIR / dict_arg,
        Path(dm.DICTIONARIES_DIR) / dict_arg,
    ]
    for cand in candidates:
        if cand.is_dir():
            meta = cand / "meta.json"
            if meta.is_file():
                return meta
        elif cand.is_file():
            return cand
    raise FileNotFoundError(
        f"Dicionário não encontrado: '{dict_arg}'. "
        f"Informe o caminho para meta.json/capture_*.json ou um nome em {dm.DICTIONARIES_DIR}."
    )


def _normalize_template_item(item) -> list[list[list[float]]] | None:
    """Converte um item bruto em lista de mãos (21, 3) normalizadas e serializáveis."""
    arr = np.asarray(item, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[1:] == (21, 3):
        return [normalize_landmarks(hand).tolist() for hand in arr[:2]]
    if arr.size >= 63:
        return [normalize_landmarks(arr.reshape(-1, 3)[:21]).tolist()]
    return None


def build_classifier(dict_arg: str | None) -> tuple[GestureClassifier, str]:
    """Cria o GestureClassifier com um dicionário real ou com templates sintéticos."""
    if dict_arg is None:
        rng = np.random.default_rng(0)
        gestures = []
        for idx in range(5):
            lm = normalize_landmarks(rng.normal(size=(21, 3)).astype(np.float32)).tolist()
            gestures.append({
                "gesture_name": f"SYNTH_{idx}",
                "label": f"Sintético {idx + 1}",
                "handedness": "",
                "command_type": "computador",
                "command": "",
                "captured_landmarks": [lm],
                "reference_landmarks": [lm],
            })
        dict_data = {
            "name": "sintetico",
            "threshold": DEFAULT_THRESHOLD,
            "mode": "dinamico",
            "gestures": gestures,
        }
        return GestureClassifier(dict_data), "sintético (5 gestos)"

    source = resolve_dict_source(dict_arg)
    data = json.loads(source.read_text(encoding="utf-8"))

    # Caso 1: arquivo meta.json no esquema padrão do sistema (com fallback p/ chaves legadas)
    if isinstance(data, dict) and "gestures" in data:
        dict_dir = source.parent
        # Se captured_landmarks_path apontar para pasta antiga (ex.: share-code),
        # re-aponta para a subpasta local quando ela existir ao lado de meta.json.
        for g in data.get("gestures", []):
            if not isinstance(g, dict):
                continue
            lm_path = g.get("captured_landmarks_path", "")
            if lm_path and not Path(lm_path).is_file():
                folder_key = g.get("label") or g.get("gesture_name") or ""
                local_dir = dict_dir / dm.safe_gesture_name(folder_key)
                local_captures = sorted(local_dir.glob("*.json")) if local_dir.is_dir() else []
                if local_captures:
                    g["captured_landmarks_path"] = str(local_captures[0])
            if not any(g.get(k) for k in ("captured_landmarks_path", "reference_landmarks", "captured_landmarks")):
                for key in ("normalized_landmarks", "landmarks", "templates", "samples"):
                    if g.get(key):
                        found = _normalize_template_item(g[key])
                        if found:
                            g["captured_landmarks"] = found
                            g["reference_landmarks"] = found
                            break
        clf = GestureClassifier(data)
        total_templates = sum(len(g["templates"]) for g in clf.gestures)
        if total_templates == 0:
            raise RuntimeError(f"Nenhum template de 21 landmarks válido em {source}")
        return clf, f"{data.get('name', source.stem)} ({len(clf.gestures)} gestos, {total_templates} templates)"

    # Caso 2: arquivo individual de captura (capture_XXXX.json)
    if isinstance(data, dict) and "normalized_landmarks" in data:
        parsed = _normalize_template_item(data["normalized_landmarks"])
        if not parsed:
            raise RuntimeError(f"Captura sem 21 landmarks válidos em {source}")
        dict_data = {
            "name": source.stem,
            "threshold": DEFAULT_THRESHOLD,
            "mode": "dinamico",
            "gestures": [{
                "gesture_name": data.get("gesture_name", "GESTURE_0"),
                "label": data.get("label", source.stem),
                "handedness": data.get("handedness", ""),
                "command_type": "computador",
                "command": "",
                "captured_landmarks": parsed,
                "reference_landmarks": parsed,
            }],
        }
        return GestureClassifier(dict_data), f"{source.name} (1 gesto, 1 template)"

    # Caso 3: fallback legado/genérico (lista ou chaves landmarks/templates/samples)
    entries = data if isinstance(data, list) else [data]
    gestures = []
    for idx, entry in enumerate(entries):
        if isinstance(entry, dict):
            found = None
            for key in ("reference_landmarks", "captured_landmarks", "normalized_landmarks",
                        "landmarks", "templates", "samples"):
                block = entry.get(key)
                if block:
                    found = _normalize_template_item(block)
                    if found:
                        break
            if not found:
                continue
            label = entry.get("label") or entry.get("gesture_name") or f"Gesto {idx + 1}"
            gestures.append({
                "gesture_name": entry.get("gesture_name", label),
                "label": label,
                "handedness": entry.get("handedness", ""),
                "command_type": "computador",
                "command": "",
                "captured_landmarks": found,
                "reference_landmarks": found,
            })
        else:
            found = _normalize_template_item(entry)
            if found:
                gestures.append({
                    "gesture_name": f"GESTURE_{idx}",
                    "label": f"Gesto {idx + 1}",
                    "handedness": "",
                    "command_type": "computador",
                    "command": "",
                    "captured_landmarks": found,
                    "reference_landmarks": found,
                })

    if not gestures:
        raise RuntimeError(f"Nenhum template de 21 landmarks em {source}")

    dict_data = {
        "name": source.stem,
        "threshold": DEFAULT_THRESHOLD,
        "mode": "dinamico",
        "gestures": gestures,
    }
    return GestureClassifier(dict_data), f"{source.name} ({len(gestures)} gestos)"


def summarize(xs: list[float]) -> tuple[float, float, float]:
    if not xs:
        return float("nan"), float("nan"), float("nan")
    p95 = float(np.percentile(xs, 95))
    if len(xs) == 1:
        return xs[0], 0.0, p95
    return statistics.mean(xs), statistics.stdev(xs), p95


def print_status(msg: str) -> None:
    print(f"\r{msg:<78}", end="", flush=True)


def draw_preview_overlay(frame: np.ndarray, result, status_text: str) -> np.ndarray:
    vis = frame.copy()
    h, w = vis.shape[:2]
    if result and result.hand_landmarks:
        for hand in result.hand_landmarks:
            for lm in hand:
                cx, cy = int(lm.x * w), int(lm.y * h)
                cv2.circle(vis, (cx, cy), 4, (80, 220, 130), -1, cv2.LINE_AA)
    cv2.rectangle(vis, (0, 0), (w, 34), (20, 24, 34), -1)
    cv2.putText(vis, status_text, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (240, 245, 255), 1, cv2.LINE_AA)
    return vis


def main() -> int:
    default_model = SCRIPT_DIR / "hand_landmarker.task"
    parser = argparse.ArgumentParser(
        description="Medir latência por estágio do pipeline (modo IMAGE, 640×480)."
    )
    parser.add_argument(
        "--camera",
        type=str,
        default="auto",
        help="Índice da câmera (ex: 0, 1) ou 'auto' para selecionar a câmera física integrada.",
    )
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--frames", type=int, default=300, help="Quadros válidos a registrar (após aquecimento).")
    parser.add_argument("--warmup", type=int, default=30, help="Quadros com mão visível descartados antes da medição.")
    parser.add_argument("--csv", type=Path, default=Path("latencia_ensaios.csv"))
    parser.add_argument("--dict", type=str, default=None, dest="dict_arg",
                        help="Nome do dicionário, pasta ou caminho para meta.json / capture_*.json.")
    parser.add_argument("--model", type=Path, default=default_model)
    parser.add_argument("--download-model", action="store_true")
    parser.add_argument("--flip", action=argparse.BooleanOptionalAction, default=True,
                        help="Espelha horizontalmente o quadro (use --no-flip para desativar).")
    parser.add_argument("--preview", action="store_true",
                        help="Exibe janela com a câmera durante a medição (tecla q ou ESC encerra).")
    parser.add_argument("--timeout", type=float, default=0.0,
                        help="Tempo máximo total em segundos (0 = sem limite).")
    args = parser.parse_args()

    if args.frames <= 0:
        print("--frames deve ser maior que zero.", file=sys.stderr)
        return 1
    if args.warmup < 0:
        print("--warmup não pode ser negativo.", file=sys.stderr)
        return 1

    model_path = args.model
    if not model_path.exists():
        if args.download_model:
            ensure_hand_landmarker_model(str(model_path))
        else:
            print(
                f"Modelo não encontrado em {model_path}. "
                "Copie hand_landmarker.task para a pasta do script ou passe --download-model.",
                file=sys.stderr,
            )
            return 1

    try:
        classifier, dict_desc = build_classifier(args.dict_arg)
    except Exception as exc:
        print(f"Erro ao carregar dicionário: {exc}", file=sys.stderr)
        return 1

    need_symbolic = classifier.mode == MODE_STRICT
    recognizer_stub = HandGestureRecognizer.__new__(HandGestureRecognizer) if need_symbolic else None

    landmarker = load_landmarker(model_path)
    try:
        cap, cam_index, backend_name = open_camera(args.camera, args.width, args.height)
    except Exception as exc:
        landmarker.close()
        print(f"Erro ao abrir câmera: {exc}", file=sys.stderr)
        return 1

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Câmera {cam_index} aberta via {backend_name} em {actual_w}x{actual_h} (pedido: {args.width}x{args.height}).")
    print(f"Dicionário: {dict_desc} | Modo: {classifier.mode} | Espelhar: {args.flip}")
    print(f"MediaPipe: IMAGE | Aquecimento: {args.warmup} quadros com mão | Medição: {args.frames} quadros.")
    if args.preview:
        print("Prévia ativa (não entra na soma de latência por estágio). Pressione 'q' ou ESC para interromper.")

    stages = (
        "captura_ms",
        "espelhamento_ms",
        "mediapipe_ms",
        "normalizacao_ms",
        "classificador_ms",
        "processamento_ms",
        "total_ms",
    )
    samples: dict[str, list[float]] = defaultdict(list)
    rows: list[dict] = []
    kept = 0
    hand_warmup = 0
    no_hand_frames = 0
    read_failures = 0
    t_start = time.perf_counter()
    t_measure0: float | None = None
    last_status_t = 0.0

    try:
        while kept < args.frames:
            if args.timeout > 0 and (time.perf_counter() - t_start) >= args.timeout:
                print()
                print(f"Tempo limite de {args.timeout:.1f}s atingido.", file=sys.stderr)
                break

            t0 = time.perf_counter()
            ok, frame = cap.read()
            t1 = time.perf_counter()
            if not ok or frame is None:
                read_failures += 1
                if read_failures >= 10:
                    print()
                    print("Falha contínua ao ler quadros da câmera.", file=sys.stderr)
                    break
                continue
            read_failures = 0

            if args.flip:
                frame = cv2.flip(frame, 1)
            t2 = time.perf_counter()

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = landmarker.detect(mp_image)
            t3 = time.perf_counter()

            now = time.perf_counter()
            if not result.hand_landmarks:
                no_hand_frames += 1
                if now - last_status_t >= 0.2:
                    phase = (
                        f"Aquecimento {hand_warmup}/{args.warmup}"
                        if hand_warmup < args.warmup
                        else f"Medindo {kept}/{args.frames}"
                    )
                    print_status(f"Aguardando mão na câmera... ({phase}, sem mão: {no_hand_frames})")
                    last_status_t = now
                if args.preview:
                    vis = draw_preview_overlay(frame, result, "Aguardando mao... (q/ESC sai)")
                    cv2.imshow("Medicao de Latencia", vis)
                    if (cv2.waitKey(1) & 0xFF) in (27, ord("q")):
                        break
                continue

            hands_info = []
            for idx, hand_lms in enumerate(result.hand_landmarks):
                handedness = "Right"
                if result.handedness and idx < len(result.handedness):
                    handedness = result.handedness[idx][0].category_name
                if not args.flip:
                    handedness = "Left" if handedness == "Right" else "Right"

                vec = normalize_landmarks(hand_lms)
                entry = {
                    "handedness": handedness,
                    "normalized_landmarks": vec,
                }
                if need_symbolic and recognizer_stub is not None:
                    entry["gesture"] = recognizer_stub.get_gesture_name(hand_lms, handedness)
                hands_info.append(entry)
            t4 = time.perf_counter()

            detail = classifier.classify_detailed(hands_info)
            best = detail["best_distance"]
            t5 = time.perf_counter()

            if hand_warmup < args.warmup:
                hand_warmup += 1
                if hand_warmup == args.warmup:
                    t_measure0 = time.perf_counter()
                if now - last_status_t >= 0.15:
                    print_status(f"Aquecimento com mão: {hand_warmup}/{args.warmup}")
                    last_status_t = now
                if args.preview:
                    vis = draw_preview_overlay(frame, result, f"Aquecimento {hand_warmup}/{args.warmup}")
                    cv2.imshow("Medicao de Latencia", vis)
                    if (cv2.waitKey(1) & 0xFF) in (27, ord("q")):
                        break
                continue

            if t_measure0 is None:
                t_measure0 = t0

            closest = detail.get("closest")
            rec = {
                "quadro": kept + 1,
                "captura_ms": (t1 - t0) * 1000.0,
                "espelhamento_ms": (t2 - t1) * 1000.0,
                "mediapipe_ms": (t3 - t2) * 1000.0,
                "normalizacao_ms": (t4 - t3) * 1000.0,
                "classificador_ms": (t5 - t4) * 1000.0,
                "processamento_ms": (t5 - t1) * 1000.0,
                "total_ms": (t5 - t0) * 1000.0,
                "e_min": best,
                "gesto_proximo": closest["label"] if closest else "",
            }
            rows.append(rec)
            for key in stages:
                samples[key].append(rec[key])
            kept += 1

            if now - last_status_t >= 0.15 or kept == args.frames:
                print_status(f"Medindo: {kept}/{args.frames} | total={rec['total_ms']:.1f}ms | proc={rec['processamento_ms']:.1f}ms")
                last_status_t = now

            if args.preview:
                lbl = closest["label"] if closest else "—"
                vis = draw_preview_overlay(
                    frame, result, f"Medindo {kept}/{args.frames} | {lbl} E={best:.3f}"
                )
                cv2.imshow("Medicao de Latencia", vis)
                if (cv2.waitKey(1) & 0xFF) in (27, ord("q")):
                    break
    except KeyboardInterrupt:
        print("\nInterrompido pelo usuário.")
    finally:
        cap.release()
        landmarker.close()
        if args.preview:
            cv2.destroyAllWindows()

    print()
    elapsed = (time.perf_counter() - t_measure0) if t_measure0 is not None else 0.0
    fps = kept / elapsed if elapsed > 0 else float("nan")

    if kept == 0:
        print("Nenhum quadro válido com mão visível foi registrado. Posicione a mão diante da câmera e tente novamente.")
        return 2

    print()
    print(f"{'estágio':<20} {'média (ms)':>12} {'DP (ms)':>10} {'p95 (ms)':>10}  n={kept}")
    print("-" * 60)
    for key in stages:
        mean, sd, p95 = summarize(samples[key])
        print(f"{key:<20} {mean:12.2f} {sd:10.2f} {p95:10.2f}")
    print()
    print(f"FPS efetivo na fase de medição ({kept} quadros em {elapsed:.2f}s): {fps:.1f}")
    print("Obs.: 'processamento_ms' exclui a espera bloqueante de cap.read(); 'total_ms' inclui captura.")
    print(
        f"Ambiente: Python {platform.python_version()} | OpenCV {cv2.__version__} | "
        f"MediaPipe {mp.__version__} | NumPy {np.__version__} | "
        f"SO {platform.system()} {platform.release()} | CPU {platform.processor() or platform.machine()}"
    )

    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"CSV gravado em {args.csv.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
