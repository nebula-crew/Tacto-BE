"""C6용: 시점 보정 없이 '사진 속 횡단보도 진행 방향'과 '진입 선형 블록 방향'을 구한다. (담당: 은재)

시점 보정(rectify.py)은 흰 줄이 전부 같은 간격으로 잡혀야 성공해서 현장 사진에서는 대부분 실패한다(H2).
여기서는 사진을 펴지 않고 사진 속에서 바로 방향을 비교한다.

진행 방향 (WalkGeometry)
    진행 방향과 평행한 실제 선들은 사진에서 한 점(진행 방향 소실점, VP)으로 모인다.
    블록 위치에서 그 점을 향하는 방향이 그 자리의 진짜 진행 방향이다. 사진 상태에 따라 고른다.
      A2  진행 방향 선 2개 이상 : 바깥 끝라인·2차로 가운데 틈 선(흰 줄 끝점들)의 교점
      A1  진행 방향 선 1개      : 그 선 위 줄 끝점 간격(실제는 같은 간격, 사진에선 멀수록 좁음)으로 선 위의 VP
      B   크게·정면 (끝 잘림)  : 흰 줄이 사진에서도 거의 평행 → 흰 줄 다수결 각도의 수직
      C   판단 불가            : 흰 줄 다수결이 약함(페인트 벗겨짐 등) 또는 끝 잘림 + 비스듬 → 판정 안 함
    흰 줄 끝점은 끝 너머를 흰 페인트로 따라가 구분한다: 다시 안 나옴 = 바깥 끝, 아스팔트 틈 뒤 다시 나옴 = 2차로 틈,
    사람·볼라드 구멍 뒤 다시 나옴 = 가림(버림).

블록 방향 (BlockDirection)
    횡단보도로 들어가는 선형 줄(연석 따라 깔린 줄은 흰 줄과 나란해서 제외)에 대해
      1) 돌출선 무늬 방향 (칸마다 구조 텐서로 무늬 방향 → 무늬가 뚜렷한 칸끼리 다수결). 칸들이 잘 일치하면 이걸 쓴다.
      2) 아니면(낙엽·흐림·가늘게 찍힘) 블록 줄 모양: 확실히 길쭉하면 영역 긴 축, 아니면 중심선의 가장 긴 직선 부분.

실험·검증 기록: 실제 촬영 15장(정상 설치 전부 정상), 규칙 위반 사례 9장(방향 오류 4장 검출, 그중 2장은
기존 서비스가 보류로 놓친 것). 실험 스크립트와 그림은 저장소 밖 rectify_debug/에 있다.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

from .schema import MaskClass, PathStructure


@dataclass
class WalkConfig:
    work_long_side: int = 1000      # 흰 줄 찾는 작업 크기 (rectify.py와 같음)
    min_bar_area: float = 0.0004    # 흰 줄 덩어리 최소 면적 (작업 사진 면적 대비)
    maj_win_deg: float = 8.0        # 흰 줄 각도 다수결 구간 ±
    maj_share: float = 0.7          # 다수결 구간에 든 줄 비율(개수·길이 둘 다) 최소
    min_bars: int = 4               # 다수결에 든 줄 최소 개수
    closeup_len: float = 0.30       # 줄 평균 길이가 사진 폭의 이 비율 이상이고
    closeup_spread_deg: float = 1.0 # 각도 퍼짐이 이 이하면(크게 찍힌 확대 사진) 줄 3개로도 판정
    edge_margin: float = 0.015      # 사진 가장자리에서 이만큼 안쪽 끝점만 진짜 끝으로 본다
    edge_tol: float = 0.016         # 진행 방향 선 맞추기 허용 오차 (대각선 대비)
    min_line_vs_stripe_deg: float = 15.0  # 진행 방향 선은 흰 줄과 이 각도 이상 벌어져야 함
    occlude_share: float = 0.5      # 끝점 너머 틈 중 횡단보도가 아닌 비율이 이 이상이면 가림
    split_close: float = 0.15       # 2차로 틈 양쪽 선이 폭의 이 비율보다 가까우면 한 선만 씀
    spacing_max_err: float = 0.15   # A1: 줄 간격 모델 오차 허용
    b_spread_deg: float = 3.0       # B: 흰 줄 각도 퍼짐이 이 이하면 '거의 평행'
    b_center: float = 0.25          # B: 블록이 사진 가운데에서 폭의 이 비율 안일 때만


@dataclass
class BlockConfig:
    near: float = 0.15              # 진입 줄: 횡단보도(또는 이어진 블록 덩어리)에서 대각선의 이 비율 안
    curb_vs_stripe_deg: float = 30.0  # 흰 줄(차도) 방향과 이 안으로 나란하면 연석 따라 깔린 줄 → 제외
    ridge_min_agree: float = 0.6    # 돌출선 칸 방향 일치도가 이 이상이면 돌출선으로 블록 방향을 정함


@dataclass
class WalkGeometry:
    mode: str                        # "A2" | "A1" | "B" | "C"
    note: str = ""
    vp: Optional[np.ndarray] = None  # 진행 방향 소실점 (동차좌표, A2·A1)
    stripe_angle: Optional[float] = None
    lines: list = field(default_factory=list)  # 진행 방향 선 (점, 방향)

    @property
    def ok(self) -> bool:
        return self.mode != "C"

    def angle_at(self, p) -> float:
        """사진 좌표 p에서의 진행 방향 각도 (0~180°, 0=오른쪽, 위쪽 +)."""
        if self.vp is not None:
            if abs(self.vp[2]) < 1e-9:
                v = self.vp[:2]
            else:
                v = self.vp[:2] / self.vp[2] - np.asarray(p, float)
            return angle(*v)
        return (self.stripe_angle + 90) % 180


@dataclass
class BlockDirection:
    angle: float          # 블록이 안내하는 방향 (0~180°)
    tip: np.ndarray       # 횡단보도 쪽 끝 (사진 좌표)
    source: str           # "ridge" | "strip" | "centerline"
    agree: Optional[float] = None  # 돌출선 칸 일치도 (ridge일 때)


def angle(dx: float, dy: float) -> float:
    """사진 좌표 벡터 → 0~180° (0=오른쪽, 위쪽이 +)."""
    return math.degrees(math.atan2(-dy, dx)) % 180


def adiff(a: float, b: float) -> float:
    d = abs(a - b) % 180
    return min(d, 180 - d)


# ---------------------------------------------------------------------------
# 흰 줄
# ---------------------------------------------------------------------------


def _paint_mask(gray: np.ndarray, cw: np.ndarray) -> np.ndarray:
    t, _ = cv2.threshold(gray[cw].reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    paint = ((gray > t) & cw).astype(np.uint8)
    return cv2.morphologyEx(paint, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))


def _bars(paint: np.ndarray, min_area: int) -> list[dict]:
    n, cc, st, _ = cv2.connectedComponentsWithStats(paint)
    bars = []
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] < min_area:
            continue
        x, y, w, h = st[i, :4]
        ys, xs = np.nonzero(cc[y:y + h, x:x + w] == i)
        pts = np.c_[xs + x, ys + y].astype(np.float64)
        c = pts.mean(0)
        ev, evec = np.linalg.eigh(np.cov((pts - c).T))
        if ev[0] <= 1e-6 or ev[1] / ev[0] < 6.0:  # 길쭉한 것만
            continue
        u = evec[:, 1]
        if u[0] < 0:
            u = -u
        sp = (pts - c) @ u
        bars.append(dict(c=c, u=u, left=c + u * sp.min(), right=c + u * sp.max(), ang=angle(*u)))
    return bars


def _majority(bars: list[dict], win: float):
    """흰 줄 각도 다수결 (줄 길이 가중). → 구성원, 평균 각도, 퍼짐(°), 길이 비율"""
    angs = np.array([b["ang"] for b in bars])
    lens = np.array([np.hypot(*(b["right"] - b["left"])) for b in bars])
    best = max(range(len(bars)), key=lambda i: lens[[adiff(angs[i], a) <= win for a in angs]].sum())
    sel = np.array([adiff(b["ang"], angs[best]) <= win for b in bars])
    mem = [b for b, m in zip(bars, sel) if m]
    w = lens[sel]
    z = (w * np.exp(2j * np.radians([b["ang"] for b in mem]))).sum() / w.sum()
    mean = math.degrees(np.angle(z) / 2) % 180
    spread = math.degrees(math.sqrt(max(0.0, -2 * math.log(max(abs(z), 1e-9)))) / 2)
    return mem, mean, spread, float(w.sum() / lens.sum())


def _ransac_line(pts: np.ndarray, tol: float, iters: int = 400, seed: int = 0):
    if len(pts) < 3:
        return None
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(iters):
        i, j = rng.choice(len(pts), 2, replace=False)
        d = pts[j] - pts[i]
        if np.hypot(*d) < 1e-6:
            continue
        d = d / np.hypot(*d)
        inl = np.abs((pts - pts[i]) @ np.array([-d[1], d[0]])) <= tol
        if best is None or inl.sum() > best.sum():
            best = inl
    if best is None or best.sum() < 3:
        return None
    q = pts[best]
    c = q.mean(0)
    d = np.linalg.eigh(np.cov((q - c).T))[1][:, 1]
    return c, d, best


def _vp_from_spacing(c: np.ndarray, d: np.ndarray, pts: np.ndarray):
    """한 직선 위 같은 간격 점들(사진에선 멀수록 좁음) → 그 직선 위 소실점, 모델 오차. rectify.py 2단계와 같은 모델."""
    s = np.sort((pts - c) @ d)
    if len(s) < 3:
        return None, None
    gaps = np.diff(s)
    steps = []
    for i, g in enumerate(gaps):
        nb = [gaps[j] for j in (i - 1, i + 1) if 0 <= j < len(gaps)]
        r = g / (min(nb) if nb else g)
        steps.append(2 if 1.7 < r < 2.4 else 1)  # 줄 하나 빠짐
    k = np.r_[0, np.cumsum(steps)].astype(float)
    (a, b, cc), *_ = np.linalg.lstsq(np.column_stack([k, np.ones_like(k), -k * s]), s, rcond=None)
    pred = (a * k + b) / (cc * k + 1)
    unit = np.diff(s) / np.diff(k)
    local = np.r_[unit[0], (unit[:-1] + unit[1:]) / 2, unit[-1]]
    err = float(np.max(np.abs(pred - s) / np.maximum(local, 1e-9)))
    if abs(cc) < 1e-9:
        return np.array([d[0], d[1], 0.0]), err
    p = c + d * (a / cc)
    return np.array([p[0], p[1], 1.0]), err


def estimate_walk(image_bgr: np.ndarray, label: np.ndarray, cfg: Optional[WalkConfig] = None) -> WalkGeometry:
    """사진 속 횡단보도 진행 방향."""
    cfg = cfg or WalkConfig()
    cwf = label == MaskClass.CROSSWALK
    if not cwf.any():
        return WalkGeometry("C", "횡단보도 없음")
    H, W = label.shape[:2]
    s = min(1.0, cfg.work_long_side / max(H, W))
    w, h = round(W * s), round(H * s)
    gray = cv2.cvtColor(cv2.resize(image_bgr, (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    cw = cv2.erode(cv2.resize(cwf.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST),
                   np.ones((3, 3), np.uint8)).astype(bool)
    if not cw.any():
        return WalkGeometry("C", "횡단보도 영역이 너무 작음")
    paint = _paint_mask(gray, cw)
    bars = _bars(paint, round(cfg.min_bar_area * w * h))
    for b in bars:  # 원본 좌표로
        for key in ("c", "left", "right"):
            b[key] = b[key] / s
    if len(bars) < 3:
        return WalkGeometry("C", f"흰 줄 {len(bars)}개")
    mem, s_ang, spread, share = _majority(bars, cfg.maj_win_deg)
    mean_len = float(np.mean([np.hypot(*(b["right"] - b["left"])) for b in mem])) / W
    need = 3 if (mean_len >= cfg.closeup_len and spread <= cfg.closeup_spread_deg) else cfg.min_bars
    if share < cfg.maj_share or len(mem) / len(bars) < cfg.maj_share or len(mem) < need:
        return WalkGeometry("C", f"흰 줄 각도가 갈림 ({len(mem)}/{len(bars)}개, 길이 {share:.0%})", stripe_angle=s_ang)

    paintf = cv2.resize(paint, (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
    mx, my = cfg.edge_margin * W, cfg.edge_margin * H

    def end_kind(b, side):
        u = b["u"] if side == "right" else -b["u"]
        n_gap = n_not = 0
        for frac in np.linspace(0.006, 0.12, 40):
            q = b[side] + u * frac * W
            xi, yi = int(q[0]), int(q[1])
            if not (0 <= xi < W and 0 <= yi < H):
                return "outer"
            if paintf[yi, xi] and frac > 0.012:
                return "occluded" if n_gap and n_not / n_gap >= cfg.occlude_share else "split"
            n_gap += 1
            n_not += not cwf[yi, xi]
        return "outer"

    ends = []  # (점, 줄 번호, 쪽, 종류)
    for i, b in enumerate(mem):
        for side in ("left", "right"):
            p = b[side]
            if not (mx < p[0] < W - mx and my < p[1] < H - my):
                continue  # 사진 가장자리에 닿음 → 잘렸을 수 있음
            kd = end_kind(b, side)
            if kd != "occluded":
                ends.append((p, i, side, kd))

    # 진행 방향 선: 왼쪽 끝점끼리, 오른쪽 끝점끼리 따로 (2차로 틈 양쪽 선이 섞이면 엉뚱한 사선이 맞춰짐)
    tol = cfg.edge_tol * math.hypot(W, H)
    s_dir = np.array([math.cos(math.radians(s_ang)), -math.sin(math.radians(s_ang))])
    lines = []  # (점, 방향, 인라이어 점들, 2차로 틈 비율)
    for side in ("left", "right"):
        pool = [e for e in ends if e[2] == side]
        for _ in range(3):
            if len(pool) < 3:
                break
            pts = np.array([e[0] for e in pool])
            fit = _ransac_line(pts, tol, seed=len(lines))
            if fit is None:
                break
            inl = fit[2]
            if len({pool[j][1] for j in np.nonzero(inl)[0]}) < 3 or \
                    abs(fit[1] @ s_dir) > math.cos(math.radians(cfg.min_line_vs_stripe_deg)):
                break
            split = float(np.mean([pool[j][3] == "split" for j in np.nonzero(inl)[0]]))
            lines.append((fit[0], fit[1], pts[inl], split))
            pool = [pool[j] for j in range(len(pool)) if not inl[j]]

    def far_apart(a, b):
        return abs((b[2].mean(0) - a[0]) @ np.array([-a[1][1], a[1][0]])) >= cfg.split_close * W

    def spacing_err(l):
        e = _vp_from_spacing(l[0], l[1], l[2])[1]
        return e if e is not None else 9.9

    # 붙은 평행선 = 2차로 가운데 틈의 양쪽 선일 때만 한 선(간격이 잘 맞는 쪽)으로 줄인다.
    # (멀리 작게 찍힌 횡단보도의 바깥 끝라인 두 개는 가까워도 그대로 둔다)
    if len(lines) >= 2 and all(l[3] >= 0.5 for l in lines) and \
            not any(far_apart(a, b) for i, a in enumerate(lines) for b in lines[i + 1:]):
        lines = [min(lines, key=spacing_err)]

    geo_lines = [(l[0], l[1]) for l in lines]
    if len(lines) >= 2:
        L = np.array([np.cross([*c, 1], [*(c + d), 1]) for c, d, *_ in lines], float)
        L = L / np.linalg.norm(L[:, :2], axis=1, keepdims=True)
        vp = np.linalg.svd(L)[2][-1]
        return WalkGeometry("A2", f"진행 방향 선 {len(lines)}개 교점", vp=vp, stripe_angle=s_ang, lines=geo_lines)
    if len(lines) == 1:
        vp, err = _vp_from_spacing(*lines[0][:3])
        if vp is not None and err <= cfg.spacing_max_err:
            return WalkGeometry("A1", f"진행 방향 선 1개 + 줄 간격 (오차 {err:.0%})", vp=vp, stripe_angle=s_ang,
                                lines=geo_lines)
    if spread <= cfg.b_spread_deg:
        return WalkGeometry("B", f"흰 줄이 거의 평행 (퍼짐 {spread:.1f}°) → 수직", stripe_angle=s_ang, lines=geo_lines)
    return WalkGeometry("C", f"끝이 잘리고 비스듬함 (퍼짐 {spread:.1f}°)", stripe_angle=s_ang, lines=geo_lines)


# ---------------------------------------------------------------------------
# 블록 방향
# ---------------------------------------------------------------------------


def _reach(label: np.ndarray, dist: np.ndarray) -> np.ndarray:
    """픽셀별 '그 픽셀이 속한 블록(선형+점형) 덩어리의 횡단보도 최소 거리'. 선형과 횡단보도 사이에 점형 줄이 두껍게
    끼어 있어도(가까이 찍은 사진) 블록으로 이어져 있으면 입구에 닿은 것으로 본다."""
    blocks = np.isin(label, [int(MaskClass.LINEAR), int(MaskClass.DOT)]).astype(np.uint8)
    n, cc = cv2.connectedComponents(blocks)
    out = np.full(label.shape, np.inf, np.float32)
    for i in range(1, n):
        m = cc == i
        out[m] = float(dist[m].min())
    return out


def _is_curb_row(line_ang: float, stripe_ang: Optional[float], cfg: BlockConfig) -> bool:
    """연석 따라 깔린 줄: 흰 줄(=차도·연석) 방향과 거의 나란함. 진입 줄이 크게 틀어진 것(C6 오류)은 빼지 않는다."""
    return stripe_ang is not None and adiff(line_ang, stripe_ang) < cfg.curb_vs_stripe_deg


def _resample(pts: np.ndarray, step: float) -> np.ndarray:
    arc = np.r_[0, np.cumsum(np.hypot(*np.diff(pts, axis=0).T))]
    if arc[-1] < step:
        return pts
    t = np.arange(0, arc[-1], step)
    return np.c_[np.interp(t, arc, pts[:, 0]), np.interp(t, arc, pts[:, 1])]


def _strip_shape(label, dist, reach, diag, stripe_ang, cfg):
    """확실히 길쭉한(긴 축/짧은 축 ≥ 2.5) 진입 선형 덩어리의 긴 축 방향."""
    H, W = label.shape
    n, cc = cv2.connectedComponents((label == MaskClass.LINEAR).astype(np.uint8))
    cands = []
    for i in range(1, n):
        m = cc == i
        if m.sum() < 0.001 * H * W:
            continue
        d0 = float(dist[m].min())
        if d0 > cfg.near * diag and float(reach[m].min()) > cfg.near * diag:
            continue
        band = m & (dist <= d0 + 0.25 * diag)
        ys, xs = np.nonzero(band)
        pts = np.c_[xs, ys].astype(float)
        c = pts.mean(0)
        ev, evec = np.linalg.eigh(np.cov((pts - c).T))
        if ev[0] <= 1e-6 or math.sqrt(ev[1] / ev[0]) < 2.5:
            continue
        d = evec[:, 1]
        if d[1] > 0:
            d = -d
        a = angle(*d)
        if _is_curb_row(a, stripe_ang, cfg):
            continue
        near = pts[np.argmin(dist[ys, xs])]
        half = 2 * math.sqrt(ev[1])
        cands.append((d0, c + d * ((near - c) @ d), a, np.array([c - d * half, c + d * half])))
    return min(cands, key=lambda c: c[0]) if cands else None


def _centerline(path, label, dist, reach, diag, stripe_ang, cfg):
    """진입 선형 중심선의 입구 쪽 400px 안에서 가장 긴 직선 부분 (끝의 꺾임·갈고리 제외)."""
    H, W = label.shape
    cands = []
    for e in path.edges:
        if e.block != MaskClass.LINEAR or e.length_px < 0.05 * diag:
            continue
        pts = np.array([(p.x, p.y) for p in e.polyline])
        d0 = dist[min(H - 1, int(pts[0][1])), min(W - 1, int(pts[0][0]))]
        d1 = dist[min(H - 1, int(pts[-1][1])), min(W - 1, int(pts[-1][0]))]
        if d1 < d0:
            pts, d0 = pts[::-1], d1
        if d0 > cfg.near * diag and reach[min(H - 1, int(pts[0][1])), min(W - 1, int(pts[0][0]))] > cfg.near * diag:
            continue
        pts = _resample(pts, 4.0)
        arc = np.r_[0, np.cumsum(np.hypot(*np.diff(pts, axis=0).T))]
        win = pts[arc <= 400]
        if len(win) < 5:
            continue
        fit = _ransac_line(win, max(4.0, 0.006 * diag), iters=200)
        if fit is None or fit[2].sum() < 5:
            continue
        d = fit[1]
        if d[1] > 0:
            d = -d
        a = angle(*d)
        if _is_curb_row(a, stripe_ang, cfg):
            continue
        cands.append((d0, pts[0], a, win[fit[2]]))
    return min(cands, key=lambda c: c[0]) if cands else None


def _ridge(image_bgr, label, dist, reach, diag, stripe_ang, near_line, cfg):
    """돌출선 무늬 방향: 진입 줄 주변 선형 픽셀(테두리 깎음)을 칸으로 나눠 칸마다 구조 텐서 → 무늬 뚜렷한 칸끼리 다수결."""
    H, W = label.shape
    lin = (label == MaskClass.LINEAR).astype(np.uint8)
    half_all = cv2.distanceTransform(lin, cv2.DIST_L2, 5)
    if near_line is not None:  # 진입 줄을 잰 경우 그 선 주변만
        hw = float(np.median([half_all[min(H - 1, int(y)), min(W - 1, int(x))] for x, y in near_line]) or 10)
        band = np.zeros((H, W), np.uint8)
        cv2.polylines(band, [near_line.astype(np.int32)], False, 1, max(3, int(2.2 * hw)))
        region = lin.astype(bool) & band.astype(bool)
    else:
        n, cc = cv2.connectedComponents(lin)
        cands = []
        for i in range(1, n):
            m = cc == i
            if m.sum() < 0.001 * H * W:
                continue
            d0 = float(dist[m].min())
            if d0 > cfg.near * diag and float(reach[m].min()) > cfg.near * diag:
                continue
            band_ = m & (dist <= d0 + 0.25 * diag)
            yy, xx = np.nonzero(band_)
            pts = np.c_[xx, yy].astype(float)
            c = pts.mean(0)
            ev, evec = np.linalg.eigh(np.cov((pts - c).T))
            if ev[0] > 1e-6 and math.sqrt(ev[1] / ev[0]) >= 1.5 and _is_curb_row(angle(*evec[:, 1]), stripe_ang, cfg):
                continue
            cands.append((d0, band_))
        if not cands:
            return None
        region = min(cands, key=lambda c: c[0])[1]
        hw = float(half_all[region].max()) if region.any() else 10.0
    er = max(2, int(0.25 * hw))
    region = cv2.erode(region.astype(np.uint8), np.ones((2 * er + 1, 2 * er + 1), np.uint8)).astype(bool)
    if region.sum() < 300:
        return None
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    ys, xs = np.nonzero(region)
    k = int(np.argmin(dist[ys, xs]))
    tip = np.array([xs[k], ys[k]], float)

    def tensor(sig):
        g = cv2.GaussianBlur(gray, (0, 0), sig) - cv2.GaussianBlur(gray, (0, 0), 3 * sig)
        gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
        return gx * gx, gy * gy, gx * gy

    def orient(jxx, jyy, jxy):
        th = 0.5 * math.atan2(2 * jxy, jxx - jyy)  # 밝기 변화가 가장 큰 방향
        coh = math.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / max(jxx + jyy, 1e-9)
        return angle(-math.sin(th), math.cos(th)), coh  # 그 수직 = 돌출선 방향

    tens = [tensor(sg) for sg in (max(0.8, hw / 16), max(1.2, hw / 8))]
    cell = max(12, int(hw * 0.7))
    good = []
    for y0 in range(int(ys.min()), int(ys.max()) + 1, cell):
        for x0 in range(int(xs.min()), int(xs.max()) + 1, cell):
            m = region[y0:y0 + cell, x0:x0 + cell]
            if m.size == 0 or m.sum() < 0.5 * m.size:
                continue
            sl = (slice(y0, y0 + cell), slice(x0, x0 + cell))
            a, c = max((orient(float(xx[sl][m].sum()), float(yy[sl][m].sum()), float(xy[sl][m].sum()))
                        for xx, yy, xy in tens), key=lambda r: r[1])
            if c >= 0.25:
                good.append((a, c))
    if len(good) < 2:
        return None
    wts = np.array([c ** 2 for _, c in good])
    z = (wts * np.exp(2j * np.radians([a for a, _ in good]))).sum() / wts.sum()
    return math.degrees(np.angle(z) / 2) % 180, float(abs(z)), tip


def block_direction(image_bgr: np.ndarray, label: np.ndarray, path: PathStructure, stripe_angle: Optional[float],
                    cfg: Optional[BlockConfig] = None) -> Optional[BlockDirection]:
    """횡단보도로 들어가는 선형 블록의 안내 방향. 선형 진입 줄이 없으면 None (C6 대상 아님)."""
    cfg = cfg or BlockConfig()
    cw = label == MaskClass.CROSSWALK
    if not cw.any():
        return None
    H, W = label.shape
    diag = math.hypot(W, H)
    dist = cv2.distanceTransform((~cw).astype(np.uint8), cv2.DIST_L2, 5)
    reach = _reach(label, dist)
    strip = _strip_shape(label, dist, reach, diag, stripe_angle, cfg)
    center = _centerline(path, label, dist, reach, diag, stripe_angle, cfg)
    near_line = None
    if strip is not None:
        near_line = strip[3]
    elif center is not None:
        near_line = center[3]
    rg = _ridge(image_bgr, label, dist, reach, diag, stripe_angle, near_line, cfg)
    if rg is not None and rg[1] >= cfg.ridge_min_agree:
        return BlockDirection(angle=rg[0], tip=rg[2], source="ridge", agree=rg[1])
    if strip is not None:
        return BlockDirection(angle=strip[2], tip=strip[1], source="strip", agree=None if rg is None else rg[1])
    if center is not None:
        return BlockDirection(angle=center[2], tip=center[1], source="centerline", agree=None if rg is None else rg[1])
    return None

