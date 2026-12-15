"""분석 입력 크기 실험: 폰 원본 사진을 몇 px로 줄여 분석하는 게 맞는가.

AI Hub 점자블록 원본 사진(대부분 4000px 이상)과 사람이 그린 '점자블럭 불량전체' 폴리곤(블록 영역 정답)으로
크기별 블록 인식 정확도(IoU)와 분석 시간을 잰다. 결과: docs/experiments/INFER_SIZE.md

    .venv/bin/python scripts/eval_infer_size.py datasets/aihub_defect_originals.zip runs/infer_size --limit 100
    .venv/bin/python scripts/eval_infer_size.py --summary runs/infer_size

- full_*: 서버와 똑같이 분석 전체(모델 + 마스크 정리 + 경로 분석 + 판정)를 돌리고 시간·판정도 기록
- seg_*: 모델 + 마스크 정리만 (줄이는 방식 비교용)
- IoU는 모두 1600px 격자에서 잰다 (크기마다 격자가 다르면 비교가 안 되므로)
- 중간에 끊겨도 다시 실행하면 이미 한 사진은 건너뛴다
"""
import argparse
import json
import random
import statistics as st
import sys
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

GRID = 1600          # IoU 재는 격자
WHOLE_ID = "35"      # 점자블럭 불량전체 = 블록 영역 (training/aihub_extract.py와 같음)
FULL = {"orig": None, "2400": 2400, "1600": 1600, "1280": 1280, "1000": 1000}
SEG = {"1600_linear": (1600, cv2.INTER_LINEAR), "640_area": (640, cv2.INTER_AREA)}


def shrink(img, long_side, interp=cv2.INTER_AREA):
    h, w = img.shape[:2]
    s = long_side / max(h, w) if long_side else 1.0
    return img if s >= 1 else cv2.resize(img, (round(w * s), round(h * s)), interpolation=interp)


def block_on_grid(label, wh):
    return cv2.resize(((label == 1) | (label == 2)).astype(np.uint8), wh, interpolation=cv2.INTER_NEAREST).astype(bool)


def iou(a, b):
    u = (a | b).sum()
    return round(float((a & b).sum() / u), 4) if u else None


def run(zip_path: Path, out: Path, limit: int | None):
    from pipeline.mask_refine import refine_mask
    from pipeline.run import run_photo_detailed
    from pipeline.scene_type_segment import SceneTypeSegmenter
    from pipeline.schema import PhotoKind

    seg = SceneTypeSegmenter(ROOT / "weights/v11_best.pt", ROOT / "weights/scene4_v1_best.pt")
    z = zipfile.ZipFile(zip_path)
    files = set(z.namelist())
    names = sorted(n[:-5] for n in files if n.endswith(".json") and n[:-5] + ".jpg" in files)  # 사진 없는 라벨 제외
    random.Random(0).shuffle(names)  # 파일 이름순이면 앞쪽이 몇 개 유형에 몰려서 무작위로 고름 (seed 고정 → 재현 가능)
    names = names[:limit]
    out.mkdir(parents=True, exist_ok=True)
    res = out / "results.jsonl"
    done = {json.loads(l)["name"] for l in res.read_text().splitlines()} if res.exists() else set()
    with res.open("a") as fp:
        for i, nm in enumerate(names):
            if nm in done:
                continue
            j = json.loads(z.read(nm + ".json"))
            img = cv2.imdecode(np.frombuffer(z.read(nm + ".jpg"), np.uint8), cv2.IMREAD_COLOR)
            H, W = img.shape[:2]
            row = {"name": nm, "size": [W, H]}
            if (W, H) != (int(j["info"]["width"]), int(j["info"]["height"])):  # 회전 등으로 정답 좌표가 안 맞음
                row["skip"] = "size mismatch"
            else:
                gt = np.zeros((H, W), np.uint8)
                for a in j["annotations"]:
                    if a["label_id"] == WHOLE_ID:
                        cv2.fillPoly(gt, [np.round(np.array(a["annotation_info"])).astype(np.int32)], 1)
                g = shrink(img, GRID).shape[:2]
                wh = (g[1], g[0])
                gt_g = cv2.resize(gt, wh, interpolation=cv2.INTER_NEAREST).astype(bool)
                for k, ls in FULL.items():
                    im = shrink(img, ls)
                    t = time.perf_counter()
                    r, label, _ = run_photo_detailed(seg, im)
                    row[k] = {"iou": iou(block_on_grid(label, wh), gt_g), "sec": round(time.perf_counter() - t, 2),
                              "overall": r.overall.value,
                              "findings": sorted({f"{f.code}:{f.verdict.value}" for f in r.findings})}
                for k, (ls, interp) in SEG.items():
                    im = shrink(img, ls, interp)
                    t = time.perf_counter()
                    label, _ = seg.predict(im, PhotoKind.WIDE)
                    label, _ = refine_mask(label)
                    row[k] = {"iou": iou(block_on_grid(label, wh), gt_g), "sec": round(time.perf_counter() - t, 2)}
            fp.write(json.dumps(row, ensure_ascii=False) + "\n")
            fp.flush()
            print(f"[{i + 1}/{len(names)}] {nm} " + " ".join(
                f"{k}={row[k]['iou']}" for k in (*FULL, *SEG) if k in row), flush=True)


def summary(out: Path):
    rows = [json.loads(l) for l in (out / "results.jsonl").read_text().splitlines()]
    ok = [r for r in rows if "skip" not in r]
    print(f"사진 {len(rows)}장 (정답 좌표 안 맞아 제외 {len(rows) - len(ok)}장) → {len(ok)}장\n")
    print("| 조건 | IoU 평균 | IoU 중간값 | 0.8 이상 | 못 찾음(<0.1) | 시간 중간값 | 시간 평균 | 시간 최대 |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for k in (*FULL, *SEG):
        v = [r[k]["iou"] or 0.0 for r in ok]
        t = [r[k]["sec"] for r in ok]
        print(f"| {k} | {st.mean(v):.3f} | {st.median(v):.3f} | {sum(x >= .8 for x in v)} | {sum(x < .1 for x in v)} "
              f"| {st.median(t):.2f}s | {st.mean(t):.2f}s | {max(t):.1f}s |")
    print()
    for a, b in (("1600", "orig"), ("1600", "1600_linear"), ("640_area", "orig")):
        d = [(r[a]["iou"] or 0) - (r[b]["iou"] or 0) for r in ok]
        print(f"{a} vs {b}: {a} 나음 {sum(x > .02 for x in d)} · 비슷 {sum(abs(x) <= .02 for x in d)} · {b} 나음 {sum(x < -.02 for x in d)}")
    same = sum(r["1600"]["findings"] == r["orig"]["findings"] for r in ok)
    same_o = sum(r["1600"]["overall"] == r["orig"]["overall"] for r in ok)
    print(f"\n판정 (1600 vs 원본): 규칙별 결과 같음 {same}/{len(ok)} · 종합 판정 같음 {same_o}/{len(ok)}")
    h1 = lambda r, k: any(f.startswith("H1") for f in r[k]["findings"])
    print(f"H1(블록 인식 신뢰도 낮음 보류): 1600 {sum(h1(r, '1600') for r in ok)}장 · 원본 {sum(h1(r, 'orig') for r in ok)}장")
    sizes = sorted({max(r["size"]) for r in ok})
    print(f"원본 긴 변: {sizes[0]}~{sizes[-1]}px")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("zip", nargs="?", type=Path)
    ap.add_argument("out", nargs="?", type=Path, default=ROOT / "runs/infer_size")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--summary", type=Path)
    a = ap.parse_args()
    summary(a.summary) if a.summary else run(a.zip, a.out, a.limit)
