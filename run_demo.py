"""
MVP 시연: SDL 설계 루프를 처음부터 끝까지 한 번 돌린다.
    python run_demo.py
가상 시험기를 실제로 호출하므로 실험마다 결과가 출력된다 (약 10~30초).
"""
import os
import sys
import warnings
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sdl_loop import sample_designs, run_loop, TARGET_K
from wheel_sim import evaluate, self_check

warnings.filterwarnings("ignore")

if __name__ == "__main__":
    fem, exact = self_check()
    print(f"[가상 시험기 검증] 외팔보 처짐 FEM {fem:.4f} mm = 공식 {exact:.4f} mm\n")
    print(f"목표: 강성 {TARGET_K[0]:.0f}~{TARGET_K[1]:.0f} N/mm 안에서 셀 벽 응력이 가장 낮은 바퀴\n")
    rng = np.random.default_rng(7)
    pool = sample_designs(300, rng)                 # 후보 설계 300개
    tested, best = run_loop(pool, truth=None, n_init=8, batch=4, budget=40,
                            seed=7, verbose=True)
    # 가장 좋은 설계 다시 확인
    scores = []
    for i in tested:
        r = evaluate(*pool[i])
        lo, hi = TARGET_K
        k = r["stiffness"]
        gap = (lo - k) / lo if k < lo else ((k - hi) / hi if k > hi else 0.0)
        scores.append(r["max_stress"] * (1 + 10 * gap))
    b = tested[int(np.argmin(scores))]
    n, L, t, a = pool[b]
    r = evaluate(*pool[b])
    print(f"\n최종 추천 설계: 셀 {int(n)}개 · {int(L)}층 · 벽 {t:.2f} mm · 각도 {a:.1f}도")
    print(f"  강성 {r['stiffness']:.1f} N/mm, 셀 벽 최대 응력 {r['max_stress']:.2f} MPa, "
          f"셀 벽 질량 {r['mass']:.0f} g  (실험 {len(tested)}회)")
