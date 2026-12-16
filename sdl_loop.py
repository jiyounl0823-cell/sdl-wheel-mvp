"""
SDL 설계 루프 (AI 부분)
=======================
① DNN 대리 모델(surrogate model)이 설계 변수 → 강성·응력을 예측하고
② 강화학습의 탐색-활용(ε-greedy) 방식으로 다음에 '시험'할 설계를 고르고
③ 가상 시험기(wheel_sim.evaluate)로 측정한 결과를 데이터에 더해
④ 대리 모델을 다시 학습한다.  → ①로 반복 (폐루프, closed loop)
"""
import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from wheel_sim import BOUNDS, evaluate

# 목표: 승차감을 위한 강성 범위 안에서, 셀 벽 응력이 가장 낮은(튼튼한) 설계
TARGET_K = (50.0, 80.0)      # [N/mm] 예시 목표: 500 N에서 약 6~10 mm 눌리는 정도 (가정)


def sample_designs(n, rng):
    """설계 후보 n개를 무작위로 만든다 (열: n_cells, n_layers, t_wall, angle_deg)."""
    return np.column_stack([
        rng.integers(BOUNDS["n_cells"][0], BOUNDS["n_cells"][1] + 1, n),
        rng.integers(BOUNDS["n_layers"][0], BOUNDS["n_layers"][1] + 1, n),
        rng.uniform(*BOUNDS["t_wall"], n),
        rng.uniform(*BOUNDS["angle_deg"], n),
    ]).astype(float)


def score(stiffness, max_stress, target=TARGET_K):
    """낮을수록 좋은 점수: 목표 강성 범위 밖이면 벗어난 비율만큼 벌점."""
    lo, hi = target
    k = np.asarray(stiffness, float)
    gap = np.where(k < lo, (lo - k) / lo, np.where(k > hi, (k - hi) / hi, 0.0))
    return np.asarray(max_stress, float) * (1.0 + 10.0 * gap)


class Surrogate:
    """DNN 대리 모델: 다층 퍼셉트론(MLP) 5개 앙상블.
    log(강성), log(응력)을 함께 예측한다."""

    def __init__(self, n_models=5, seed=0):
        self.models = [
            make_pipeline(StandardScaler(),
                          MLPRegressor(hidden_layer_sizes=(64, 64), activation="relu",
                                       alpha=1e-3, learning_rate_init=3e-3,
                                       max_iter=3000, random_state=seed + m))
            for m in range(n_models)]
        self.y_scaler = StandardScaler()

    def fit(self, X, k, s):
        Y = self.y_scaler.fit_transform(np.column_stack([np.log(k), np.log(s)]))
        for m in self.models:
            m.fit(X, Y)
        return self

    def predict(self, X):
        P = np.mean([m.predict(X) for m in self.models], axis=0)
        P = self.y_scaler.inverse_transform(P)
        return np.exp(P[:, 0]), np.exp(P[:, 1])


def run_loop(pool, truth=None, n_init=8, batch=4, budget=60, eps0=0.3, eps_min=0.05,
             seed=0, verbose=False):
    """SDL 루프를 돌린다.
    pool  : 후보 설계 배열 (n, 4)
    truth : 미리 계산한 측정값 dict(k, s) (벤치마크용). None이면 매번 가상 시험기 호출
    반환  : 시험한 순서(index 배열), 시험할 때마다의 최고 점수"""
    rng = np.random.default_rng(seed)

    def measure(i):
        if truth is not None:
            return truth["k"][i], truth["s"][i]
        r = evaluate(*pool[i])
        return r["stiffness"], r["max_stress"]

    tested = list(rng.choice(len(pool), n_init, replace=False))
    K, S = map(list, zip(*[measure(i) for i in tested]))
    best = list(np.minimum.accumulate(score(K, S)))
    rnd = 0
    while len(tested) < budget:
        rnd += 1
        sur = Surrogate(seed=seed * 100 + rnd).fit(pool[tested], np.array(K), np.array(S))
        rest = np.setdiff1d(np.arange(len(pool)), tested)
        pk, ps = sur.predict(pool[rest])
        order = rest[np.argsort(score(pk, ps))]          # 활용: 예측 점수 좋은 순
        eps = max(eps_min, eps0 * (0.8 ** (rnd - 1)))
        picks = []
        for _ in range(min(batch, budget - len(tested))):
            if rng.random() < eps:                        # 탐색: 무작위
                cand = [i for i in rest if i not in picks]
                picks.append(int(rng.choice(cand)))
            else:
                picks.append(int(next(i for i in order if i not in picks)))
        for i in picks:
            k, s = measure(i)
            tested.append(i); K.append(k); S.append(s)
            best.append(min(best[-1], float(score(k, s))))
            if verbose:
                n, L, t, a = pool[i]
                print(f"[라운드 {rnd:2d}] 실험 {len(tested):2d}: 셀 {int(n)}개·{int(L)}층·"
                      f"벽 {t:.2f}mm·각도 {a:5.1f}도 → 강성 {k:6.1f} N/mm, "
                      f"응력 {s:5.2f} MPa, 지금까지 최고 점수 {best[-1]:.2f}")
    return np.array(tested), np.array(best)


def run_random(pool, truth, budget=60, seed=0):
    """비교군: 후보를 무작위 순서로 시험."""
    rng = np.random.default_rng(seed)
    order = rng.choice(len(pool), budget, replace=False)
    return order, np.minimum.accumulate(score(truth["k"][order], truth["s"][order]))
