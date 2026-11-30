"""C6 (시점 보정 없이): 사진 속 진행 방향 + 돌출선 우선 블록 방향. 합성 사진으로 확인한다.

합성 장면: 위에서 본 횡단보도(흰 줄 가로) + 그 아래 선형 블록 줄(돌출선 무늬). 흰 줄 간격을 일부러 고르지 않게 해서
시점 보정(rectify)은 실패(H2)하고, 새 C6가 그 대신 판정하는지 본다.
"""

import cv2
import numpy as np

from pipeline.rules.c_rules import check_c6_walk
from pipeline.rules.judge import judge_photo
from pipeline.run import analyze_label
from pipeline.schema import MaskClass, PhotoKind, Verdict
from pipeline.walk_direction import estimate_walk

H, W = 900, 700


def _scene(block_tilt_deg: float = 0.0, stripes=(110, 160, 205, 260, 300, 350, 395), linear=True, dot=False):
    img = np.full((H, W, 3), 70, np.uint8)
    label = np.zeros((H, W), np.uint8)
    # 횡단보도: 흰 줄 가로 (양 끝이 사진 안에 있어 끝라인 두 개가 보임)
    label[90:430, 120:580] = MaskClass.CROSSWALK
    img[90:430, 120:580] = 45
    for y in stripes:
        img[y:y + 22, 170:530] = 235
    # 진입 블록 줄: 횡단보도 바로 아래에서 시작, block_tilt_deg만큼 기울임. 돌출선은 줄 방향으로.
    cx, top, length, half = 350, 450, 380, 45
    t = np.radians(block_tilt_deg)
    d = np.array([np.sin(t), -np.cos(t)])        # 위쪽(횡단보도 쪽)으로 가는 줄 방향
    n = np.array([np.cos(t), np.sin(t)])         # 줄 폭 방향
    tip = np.array([cx, top])
    bottom = tip - d * length
    poly = np.array([tip + n * half, tip - n * half, bottom - n * half, bottom + n * half]).astype(np.int32)
    cls = MaskClass.LINEAR if linear else MaskClass.DOT
    cv2.fillPoly(label, [poly], int(cls))
    cv2.fillPoly(img, [poly], (40, 190, 230))
    if linear:  # 돌출선: 줄 방향으로 뻗은 밝은 선 여러 개
        for k in np.linspace(-half * 0.8, half * 0.8, 9):
            a, b = tip + n * k - d * 5, bottom + n * k + d * 5
            cv2.line(img, tuple(a.astype(int)), tuple(b.astype(int)), (120, 245, 255), 3)
    if dot:
        cv2.rectangle(label, (300, 440), (400, 470), int(MaskClass.DOT), -1)
    return img, label


def _wide(label, img):
    return analyze_label(label, PhotoKind.WIDE, img)


def test_walk_direction_from_both_crosswalk_edges():
    img, label = _scene()
    geo = estimate_walk(img, label)
    assert geo.mode == "A2", geo.note  # 흰 줄 양 끝라인 두 개
    assert abs(geo.angle_at((350, 450)) - 90) < 5  # 위에서 본 장면 → 진행 방향은 화면 세로


def test_straight_block_is_normal_and_tilted_block_is_c6():
    img, label = _scene(0)
    found, decided = check_c6_walk(_wide(label, img), label, img)
    assert decided and [f.verdict for f in found] == [Verdict.NORMAL], [f.message for f in found]
    assert "돌출선" in found[0].message

    img, label = _scene(40)
    found, decided = check_c6_walk(_wide(label, img), label, img)
    assert decided and found and found[0].verdict == Verdict.SUSPECTED, [f.message for f in found]
    assert found[0].clause and "약" in found[0].message


def test_no_linear_entry_is_not_a_c6_target():
    img, label = _scene(linear=False)  # 점형만 → C6 대상 아님 (C5가 다룸)
    found, decided = check_c6_walk(_wide(label, img), label, img)
    assert found == [] and decided


def test_no_image_or_no_crosswalk_leaves_c6_to_h2():
    img, label = _scene()
    assert check_c6_walk(_wide(label, img), label, None) == ([], False)
    label2 = label.copy()
    label2[label2 == MaskClass.CROSSWALK] = 0
    assert check_c6_walk(_wide(label2, img), label2, img) == ([], False)


def test_worn_stripes_with_split_angles_hold():
    img, label = _scene()
    img[90:430, 120:580] = 45  # 흰 줄을 지우고 각도가 제각각인 짧은 조각만
    for i, (x, y) in enumerate([(200, 120), (380, 180), (250, 260), (420, 330), (300, 390)]):
        a = np.radians(i * 37)
        cv2.line(img, (x, y), (int(x + 90 * np.cos(a)), int(y + 90 * np.sin(a))), (235, 235, 235), 14)
    assert estimate_walk(img, label).mode == "C"


def test_judge_uses_new_c6_when_rectification_fails():
    """시점 보정 실패(흰 줄 간격 불규칙) → C6는 새 방식으로 판정, H2는 C4 돌출선 방향만 보류."""
    img, label = _scene(40, stripes=(110, 150, 230, 255, 330, 352, 400))  # 간격이 크게 불규칙 → 보정 실패
    a = _wide(label, img)
    assert a.rectification is not None and not a.rectification.ok
    without = judge_photo(a, label)  # 사진 없이: 예전처럼 C6 보류
    assert not any(f.code == "C6" for f in without.findings)
    with_img = judge_photo(_wide(label, img), label, image=img)
    c6 = [f for f in with_img.findings if f.code == "C6"]
    h2 = [f for f in with_img.findings if f.code == "H2"]
    assert c6 and c6[0].verdict == Verdict.SUSPECTED
    assert h2 and "(C6)" not in h2[0].message and "C4" in h2[0].message  # H2는 C4 돌출선 방향만 보류
