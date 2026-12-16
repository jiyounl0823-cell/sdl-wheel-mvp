"""
성능 시험(벤치마크) 재현 스크립트 — 약 1분
    python benchmark.py
1) 대리 모델 예측 오차: 무작위 n개로 학습 → 학습에 안 쓴 500개 예측, MAPE(%)
2) 탐색 효율: AI 루프 vs 무작위 탐색, 각 30회(시드), 실험 60회까지
결과는 results/ 폴더에 CSV와 그림으로 저장된다.
"""
import os
import sys
import warnings
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wheel_sim import evaluate
from sdl_loop import sample_designs, score, Surrogate, run_loop, run_random

warnings.filterwarnings("ignore")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)

# 후보 설계 2,000개와 가상 시험기 측정값 (정답표)
pool = sample_designs(2000, np.random.default_rng(2026))
res = [evaluate(*d) for d in pool]
truth = {"k": np.array([r["stiffness"] for r in res]),
         "s": np.array([r["max_stress"] for r in res])}
sc = score(truth["k"], truth["s"])
best_true, top1 = sc.min(), np.sort(sc)[19]          # 최적값, 상위 1% 경계
print(f"후보 2,000개 중 최적 점수 {best_true:.3f}, 상위 1% 경계 {top1:.3f}")

# 1) 대리 모델 예측 오차
rows = []
for rep in range(5):
    perm = np.random.default_rng(500 + rep).permutation(len(pool))
    test = perm[:500]
    for n in (20, 40, 60, 100, 200):
        tr = perm[500:500 + n]
        pk, ps = Surrogate(seed=rep * 10).fit(pool[tr], truth["k"][tr], truth["s"][tr]).predict(pool[test])
        rows.append({"rep": rep, "n_train": n,
                     "mape_stiffness": np.mean(np.abs(pk - truth["k"][test]) / truth["k"][test]) * 100,
                     "mape_stress": np.mean(np.abs(ps - truth["s"][test]) / truth["s"][test]) * 100})
acc = pd.DataFrame(rows)
acc.to_csv(os.path.join(OUT, "surrogate_accuracy.csv"), index=False)
print("\n[대리 모델 예측 오차, 5회 중앙값 %]")
print(acc.groupby("n_train")[["mape_stiffness", "mape_stress"]].median().round(1))

# 2) 탐색 효율
B, seeds = 60, range(30)
ai = np.array([run_loop(pool, truth, budget=B, seed=s)[1] for s in seeds])
rd = np.array([run_random(pool, truth, budget=B, seed=1000 + s)[1] for s in seeds])


def first_hit(curves, thr):
    out = []
    for c in curves:
        h = np.where(c <= thr)[0]
        out.append(h[0] + 1 if len(h) else np.nan)
    return np.array(out)


hit_ai, hit_rd = first_hit(ai, top1), first_hit(rd, top1)
pd.DataFrame({"seed": list(seeds), "ai_experiments_to_top1pct": hit_ai,
              "random_experiments_to_top1pct": hit_rd,
              "ai_best_score_at60": ai[:, -1], "random_best_score_at60": rd[:, -1]}
             ).to_csv(os.path.join(OUT, "benchmark_search.csv"), index=False)
print(f"\n[상위 1% 설계에 도달한 횟수 (실험 {B}회 안)]")
print(f"  AI 루프 : {np.isfinite(hit_ai).sum()}/30, 필요한 실험 수 중앙값 {np.nanmedian(hit_ai):.0f}회")
print(f"  무작위  : {np.isfinite(hit_rd).sum()}/30")
print(f"[최적 설계(후보 중 1등)를 찾은 비율] AI {np.mean(ai[:, -1] <= best_true + 1e-9):.0%}, "
      f"무작위 {np.mean(rd[:, -1] <= best_true + 1e-9):.0%}")
for n in (20, 40, 60):
    print(f"  실험 {n}회 시점 최고 점수 중앙값: AI {np.median(ai[:, n - 1]):.2f}, 무작위 {np.median(rd[:, n - 1]):.2f}")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x = np.arange(1, B + 1)
    fig, ax = plt.subplots(figsize=(6, 3.5))
    for curves, col, lab, ls in ((rd, "#7A8796", "random search", "--"), (ai, "#D9622B", "AI loop", "-")):
        ax.fill_between(x, np.percentile(curves, 25, 0), np.percentile(curves, 75, 0), color=col, alpha=0.18, lw=0)
        ax.plot(x, np.median(curves, 0), color=col, ls=ls, label=lab)
    ax.axhline(best_true, color="#444", lw=0.8, ls=":")
    ax.set_ylim(5.5, 14); ax.set_xlabel("number of experiments"); ax.set_ylabel("best score so far (lower = better)")
    ax.legend(frameon=False); fig.tight_layout()
    fig.savefig(os.path.join(OUT, "benchmark_curve.png"), dpi=200)
except ImportError:
    pass
