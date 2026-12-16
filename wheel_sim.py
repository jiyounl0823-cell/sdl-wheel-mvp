"""
가상 시험기 (Virtual tester)
============================
허니컴(벌집) 구조 에어리스 휠을 2D 프레임(보) 유한요소법(FEM)으로 해석한다.
실제 SDL에서는 이 자리에 3D 프린터 + 만능재료시험기(UTM)가 들어간다.

입력(설계 변수)
- n_cells   : 원주 방향 셀 개수 (12~36)
- n_layers  : 반지름 방향 셀 층 수 (2~4)
- t_wall    : 셀 벽 두께 [mm] (0.8~2.5)
- angle_deg : 셀 벽 기울기 [도] (-20~40, 음수 = 안쪽으로 오목한 re-entrant 셀)

출력(측정값)
- stiffness  : 바닥에서 위로 누를 때의 수직 강성 [N/mm]  (낮을수록 푹신 = 승차감)
- max_stress : 셀 벽의 최대 응력 [MPa]                   (낮을수록 튼튼 = 내구성)
- mass       : 셀 벽 질량 [g]

한계: 선형 탄성, 작은 변형 가정, 2D 단면 모델. 실물 시험값과 다를 수 있다.
"""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

# ---- 고정 조건 (가정: 8인치급 킥보드 바퀴 인서트, TPU 소재) ----
R_IN, R_OUT = 55.0, 95.0     # 내경·외경 반지름 [mm]
DEPTH = 40.0                 # 바퀴 폭(면외 두께) [mm]
T_RING = 3.0                 # 안쪽·바깥쪽 링 두께 [mm]
E_MOD = 30.0                 # 탄성계수 [MPa] (TPU 95A 수준, 가정)
RHO = 1.2e-3                 # 밀도 [g/mm^3]
LOAD = 500.0                 # 바퀴 1개 하중 [N] (사람+킥보드 약 100 kg / 2)
PATCH_DEG = 15.0             # 접지 범위 (바닥 중심 ±15도)

BOUNDS = {
    "n_cells": (12, 36),
    "n_layers": (2, 4),
    "t_wall": (0.8, 2.5),
    "angle_deg": (-20.0, 40.0),
}


def build_geometry(n_cells, n_layers, angle_deg):
    """허니컴 휠의 절점(nodes)과 요소(elements)를 만든다.
    요소 kind: 0 = 셀 벽, 1 = 링."""
    n_cells, n_layers = int(n_cells), int(n_layers)
    M = 2 * n_cells
    phis = 2 * np.pi * np.arange(M) / M
    c = (R_OUT - R_IN) / n_layers
    ta = np.tan(np.radians(angle_deg))
    nodes, index, elems = [], {}, []

    def add(key, phi, r):
        if key not in index:
            index[key] = len(nodes)
            nodes.append((r * np.cos(phi), r * np.sin(phi)))
        return index[key]

    for name, r in (("in", R_IN), ("out", R_OUT)):
        ids = [add((name, i), phis[i], r) for i in range(M)]
        elems += [(ids[i], ids[(i + 1) % M], 1) for i in range(M)]

    for j in range(n_layers):                      # 지그재그 사슬
        yj = R_IN + c * (j + 0.5)
        delta = np.clip(yj * 2 * np.pi / M * ta, -0.8 * c, 0.8 * c)
        ids = []
        for i in range(M):
            s = 1 if (i + j) % 2 == 0 else -1
            ids.append(add(("c", j, i), phis[i], yj + s * delta / 2))
        elems += [(ids[i], ids[(i + 1) % M], 0) for i in range(M)]

    for j in range(n_layers - 1):                  # 사슬 사이 세로 벽
        for i in range(M):
            if (i + j) % 2 == 0:
                elems.append((index[("c", j, i)], index[("c", j + 1, i)], 0))
    last = n_layers - 1
    for i in range(M):                             # 링과 연결
        if i % 2 == 1:
            elems.append((index[("in", i)], index[("c", 0, i)], 0))
        if (i + last) % 2 == 0:
            elems.append((index[("c", last, i)], index[("out", i)], 0))
    return np.array(nodes), np.array(elems), index


def _frame_k(L, EA, EI):
    """2D 오일러-베르누이 보 요소의 국부 강성행렬 (6x6)."""
    a, b, c2, d = EA / L, 12 * EI / L**3, 6 * EI / L**2, EI / L
    return np.array([
        [a, 0, 0, -a, 0, 0],
        [0, b, c2, 0, -b, c2],
        [0, c2, 4 * d, 0, -c2, 2 * d],
        [-a, 0, 0, a, 0, 0],
        [0, -b, -c2, 0, b, -c2],
        [0, c2, 2 * d, 0, -c2, 4 * d],
    ])


def _transform(cs, sn):
    T = np.zeros((6, 6))
    R = np.array([[cs, sn, 0], [-sn, cs, 0], [0, 0, 1]])
    T[:3, :3] = R
    T[3:, 3:] = R
    return T


def solve_frame(nodes, elems, thick, fixed_nodes, loads):
    """프레임 FEM 풀이. thick: 요소별 두께, loads: {node: (fx, fy)}.
    반환: 변위 u (3N), 요소별 국부 끝단력 리스트."""
    n = len(nodes)
    rows, cols, vals, cache = [], [], [], []
    for e, (i, j, *_rest) in enumerate(elems):
        dx, dy = nodes[j] - nodes[i]
        L = np.hypot(dx, dy)
        A = DEPTH * thick[e]
        I = DEPTH * thick[e] ** 3 / 12
        kl = _frame_k(L, E_MOD * A, E_MOD * I)
        T = _transform(dx / L, dy / L)
        kg = T.T @ kl @ T
        dofs = [3 * i, 3 * i + 1, 3 * i + 2, 3 * j, 3 * j + 1, 3 * j + 2]
        for p in range(6):
            for q in range(6):
                rows.append(dofs[p]); cols.append(dofs[q]); vals.append(kg[p, q])
        cache.append((dofs, kl, T, A, I, thick[e], L))
    K = coo_matrix((vals, (rows, cols)), shape=(3 * n, 3 * n)).tocsr()
    F = np.zeros(3 * n)
    for nd, (fx, fy) in loads.items():
        F[3 * nd] += fx
        F[3 * nd + 1] += fy
    fixed = np.zeros(3 * n, bool)
    for nd in fixed_nodes:
        fixed[3 * nd:3 * nd + 3] = True
    free = ~fixed
    u = np.zeros(3 * n)
    u[free] = spsolve(K[free][:, free], F[free])
    forces = []
    for dofs, kl, T, A, I, t, L in cache:
        f = kl @ (T @ u[dofs])                     # [N1 V1 M1 N2 V2 M2]
        forces.append((f, A, I, t, L))
    return u, forces


def evaluate(n_cells, n_layers, t_wall, angle_deg):
    """설계 1개를 '시험'한다 → dict(stiffness, max_stress, mass)."""
    nodes, elems, index = build_geometry(n_cells, n_layers, angle_deg)
    M = 2 * int(n_cells)
    thick = np.where(elems[:, 2] == 1, T_RING, t_wall)
    fixed = [index[("in", i)] for i in range(M)]   # 허브(안쪽 링) 고정
    ang = np.degrees(2 * np.pi * np.arange(M) / M)
    dist = np.abs((ang - 270 + 180) % 360 - 180)   # 바닥(270도)에서의 각거리
    contact = [index[("out", i)] for i in range(M) if dist[i] <= PATCH_DEG]
    loads = {nd: (0.0, LOAD / len(contact)) for nd in contact}
    u, forces = solve_frame(nodes, elems, thick, fixed, loads)
    uy = np.mean([u[3 * nd + 1] for nd in contact])
    stiffness = LOAD / uy
    max_stress, mass = 0.0, 0.0
    for (f, A, I, t, L), kind in zip(forces, elems[:, 2]):
        if kind == 1:
            continue
        s = max(abs(f[0]) / A + abs(f[2]) * (t / 2) / I,
                abs(f[3]) / A + abs(f[5]) * (t / 2) / I)
        max_stress = max(max_stress, s)
        mass += L * A * RHO
    return {"stiffness": float(stiffness), "max_stress": float(max_stress),
            "mass": float(mass)}


def deformed_shape(n_cells, n_layers, t_wall, angle_deg):
    """그림용: 절점, 요소, 변위(mm)를 돌려준다."""
    nodes, elems, index = build_geometry(n_cells, n_layers, angle_deg)
    M = 2 * int(n_cells)
    thick = np.where(elems[:, 2] == 1, T_RING, t_wall)
    fixed = [index[("in", i)] for i in range(M)]
    ang = np.degrees(2 * np.pi * np.arange(M) / M)
    dist = np.abs((ang - 270 + 180) % 360 - 180)
    contact = [index[("out", i)] for i in range(M) if dist[i] <= PATCH_DEG]
    loads = {nd: (0.0, LOAD / len(contact)) for nd in contact}
    u, _ = solve_frame(nodes, elems, thick, fixed, loads)
    return nodes, elems, u.reshape(-1, 3)[:, :2]


def self_check():
    """해석 코드 검증: 외팔보 끝 처짐을 교과서 공식 FL^3/(3EI)와 비교."""
    L, t, Fy = 50.0, 2.0, 1.0
    nodes = np.array([[x, 0.0] for x in np.linspace(0, L, 11)])
    elems = np.array([[k, k + 1, 0] for k in range(10)])
    u, _ = solve_frame(nodes, elems, np.full(10, t), [0], {10: (0.0, Fy)})
    I = DEPTH * t**3 / 12
    exact = Fy * L**3 / (3 * E_MOD * I)
    return float(u[3 * 10 + 1]), float(exact)


if __name__ == "__main__":
    fem, exact = self_check()
    print(f"검증: FEM 처짐 {fem:.6f} mm / 공식 {exact:.6f} mm")
    print(evaluate(24, 3, 1.5, 30))
