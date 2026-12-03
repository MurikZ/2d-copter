# -*- coding: utf-8 -*-
"""
Лабораторная работа №1. ВАРИАНТ 11:
2D-квадрокоптер, полёт по waypoints (жёсткая траектория).

Слои: Perception -> Planning -> Control + физический дедлайн + Fail-Operational.
"""

import os
import mujoco
import numpy as np
import matplotlib.pyplot as plt
from collections import deque


# ---------- Пути проекта ----------
# Скрипт лежит в src/, поэтому корень — на уровень выше
BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSETS_DIR = os.path.join(BASE_DIR, "assets")
RESULTS_DIR= os.path.join(BASE_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

XML_PATH   = os.path.join(ASSETS_DIR, "quad2d.xml")


# ---------- Константы ----------
MASS, G   = 1.1, 9.81
FALL_Z    = 0.05
FALL_TH   = np.deg2rad(60.0)
T_MAX     = 30.0
TAU_MAX   = 5.0
THETA_MAX = 0.45

# 1. Модель
model = mujoco.MjModel.from_xml_path(XML_PATH)
data  = mujoco.MjData(model)
print(f"MuJoCo {mujoco.__version__}, timestep = {model.opt.timestep:.4f} с "
      f"({1/model.opt.timestep:.0f} Гц), nq={model.nq}, nu={model.nu}")

# 2. Perception

def noisy(v, sigma=0.02):
    return v + np.random.normal(0.0, sigma)


class DelayedSensor:
    """Задержка на N шагов КОНТРОЛЛЕРА."""
    def __init__(self, delay_s, ctrl_dt):
        self.n   = max(0, int(round(delay_s / ctrl_dt)))
        self.buf = deque(maxlen=self.n + 1)

    def read(self, val):
        self.buf.append(val)
        return self.buf[0]


# 3. Planning: ЖЁСТКАЯ траектория по waypoints (вариант 11)

WAYPOINTS = np.array([
    [0.0, 1.0],
    [1.0, 1.5],
    [2.0, 1.5],
    [2.0, 2.0],
    [0.0, 2.0],
])
TRAJ_TOTAL_T = 8.0


def _smoothstep(a):
    a = min(max(a, 0.0), 1.0)
    return a * a * (3.0 - 2.0 * a)


def traj_at(t, total_T=TRAJ_TOTAL_T):
    """(x*, z*) по жёсткой траектории. θ* = 0."""
    n   = len(WAYPOINTS)
    seg = total_T / (n - 1)
    i   = min(int(t // seg), n - 2)
    a   = _smoothstep((t - i * seg) / seg)
    p   = (1.0 - a) * WAYPOINTS[i] + a * WAYPOINTS[i + 1]
    return float(p[0]), float(p[1])


def waypoint_error(x, z, t):
    """Ошибка до ближайшего waypoint на текущем сегменте — для отчёта."""
    n   = len(WAYPOINTS)
    seg = TRAJ_TOTAL_T / (n - 1)
    i   = min(int(t // seg), n - 2)
    a   = _smoothstep((t - i * seg) / seg)
    target = (1.0 - a) * WAYPOINTS[i] + a * WAYPOINTS[i + 1]
    return float(np.hypot(x - target[0], z - target[1]))



# 4. Control: каскадный PD (x -> θ_des, θ -> τ, z -> T)

def planning_pd(x, z, th, xd, zd, thd, x_t, z_t):
    # --- горизонталь: PD -> желаемый наклон ---
    ax_des = 8.0 * (x_t - x) - 4.0 * xd
    theta_des = np.clip(np.arctan2(ax_des, G), -THETA_MAX, THETA_MAX)

    # --- вертикаль: PD -> требуемая тяга ---
    az_des = 12.0 * (z_t - z) - 6.0 * zd
    T = MASS * (G + az_des) / max(np.cos(th), 0.5)
    T = float(np.clip(T, 0.0, T_MAX))

    # --- угол: ужесточённый PD (было 10/3) ---
    tau = 40.0 * (theta_des - th) - 8.0 * thd
    tau = float(np.clip(tau, -TAU_MAX, TAU_MAX))

    return T, tau


# 5. Полный контур
def run(freq_hz=500, delay_s=0.0, sigma=0.0, sim_time=10.0,
        fail_detector=False, seed=42, verbose=False):
    np.random.seed(seed)

    mujoco.mj_resetData(model, data)
    data.qpos[0] = 0.0
    data.qpos[1] = 1.0
    data.qpos[2] = 0.0
    data.qvel[:] = 0.0

    dt_sim   = model.opt.timestep
    ctrl_dt  = 1.0 / freq_hz
    steps_pc = max(1, int(round(ctrl_dt / dt_sim)))

    # задерживаем ВСЕ измерения (не только z, θ)
    S = {k: DelayedSensor(delay_s, ctrl_dt)
         for k in ("x", "z", "th", "xd", "zd", "thd")}

    WIN = 50
    hist = deque(maxlen=WIN)

    t_log, x_log, z_log, th_log, err_log = [], [], [], [], []

    for step in range(int(sim_time / dt_sim)):
        if step % steps_pc == 0:
            x_t, z_t = traj_at(step * dt_sim)

            # --- Perception: шум + задержка ---
            x_raw  = data.qpos[0]
            z_raw  = data.qpos[1]
            th_raw = data.qpos[2]
            xd_raw = data.qvel[0]
            zd_raw = data.qvel[1]
            thd_raw= data.qvel[2]

            if sigma > 0:
                z_raw  = noisy(z_raw, sigma)
                th_raw = noisy(th_raw, sigma)

            x_m  = S["x"].read(x_raw)
            z_m  = S["z"].read(z_raw)
            th_m = S["th"].read(th_raw)
            xd_m = S["xd"].read(xd_raw)
            zd_m = S["zd"].read(zd_raw)
            thd_m= S["thd"].read(thd_raw)

            # Fail-Operational detector (порог 3σ², сглаживание) ---
            hist.append(z_m)
            if fail_detector and len(hist) == WIN and sigma > 0:
                if float(np.var(hist)) > 3.0 * sigma * sigma:
                    z_m = float(np.mean(hist))   # резервный источник: сглаживание

            # --- Planning + Control ---
            T, tau = planning_pd(x_m, z_m, th_m, xd_m, zd_m, thd_m, x_t, z_t)

            data.ctrl[0] = T * np.sin(th_m)   # F_x вдоль корпуса
            data.ctrl[1] = T * np.cos(th_m)   # F_z вдоль корпуса
            data.ctrl[2] = tau

        mujoco.mj_step(model, data)

        t_log.append(step * dt_sim)
        x_log.append(data.qpos[0])
        z_log.append(data.qpos[1])
        th_log.append(data.qpos[2])
        err_log.append(waypoint_error(data.qpos[0], data.qpos[1], step * dt_sim))

        if data.qpos[1] < FALL_Z or abs(data.qpos[2]) > FALL_TH:
            if verbose:
                print(f"  падение @ t={step*dt_sim:.3f} с")
            return dict(t=t_log, x=x_log, z=z_log, th=th_log, err=err_log,
                        t_fail=step * dt_sim, fell=True)

    # финальная ошибка до последнего waypoint (0, 2.0)
    final_err = float(np.hypot(data.qpos[0] - WAYPOINTS[-1][0],
                               data.qpos[1] - WAYPOINTS[-1][1]))
    return dict(t=t_log, x=x_log, z=z_log, th=th_log, err=err_log,
                t_fail=sim_time, fell=False, final_err=final_err)


# ЭКСПЕРИМЕНТ 1: baseline без контроллера

def exp1_baseline():
    print("\n=== Эксперимент 1: падение без контроллера (baseline) ===")
    mujoco.mj_resetData(model, data)
    data.qpos[1] = 1.0

    t_log, z_log, th_log = [], [], []
    for step in range(5000):
        mujoco.mj_step(model, data)
        t_log.append(step * model.opt.timestep)
        z_log.append(data.qpos[1])
        th_log.append(data.qpos[2])
        if data.qpos[1] < -0.5:
            print(f"  упал на {step*model.opt.timestep:.3f} с")
            break

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(t_log, z_log, "b")
    ax[0].axhline(FALL_Z, color="r", ls="--", label="порог падения")
    ax[0].set_xlabel("t, с"); ax[0].set_ylabel("z, м")
    ax[0].set_title("Высота без контроллера"); ax[0].grid(True); ax[0].legend()

    ax[1].plot(t_log, np.rad2deg(th_log), "g")
    ax[1].set_xlabel("t, с"); ax[1].set_ylabel("θ, °")
    ax[1].set_title("Тангаж без контроллера"); ax[1].grid(True)
    plt.tight_layout(); plt.savefig("../results/exp1_baseline.png", dpi=120); plt.show()


# Perception-график
def exp_perception():
    print("\n=== Perception: истина vs шум vs задержка ===")
    np.random.seed(42)
    mujoco.mj_resetData(model, data)
    data.qpos[1] = 1.0

    dt = model.opt.timestep
    ctrl_dt = 1.0 / 500
    steps_pc = int(round(ctrl_dt / dt))
    sensor = DelayedSensor(0.03, ctrl_dt)

    t_log, z_true, z_noisy, z_delayed = [], [], [], []

    for step in range(1500):
        if step % steps_pc == 0:
            z_m = data.qpos[1]; th_m = data.qpos[2]
            T, tau = planning_pd(0.0, z_m, th_m,
                                 data.qvel[0], data.qvel[1], data.qvel[2],
                                 0.0, 1.0)
            data.ctrl[0] = T * np.sin(th_m)
            data.ctrl[1] = T * np.cos(th_m)
            data.ctrl[2] = tau
        mujoco.mj_step(model, data)

        z = data.qpos[1]
        t_log.append(step * dt)
        z_true.append(z)
        zn = noisy(z, 0.02)
        z_noisy.append(zn)
        z_delayed.append(sensor.read(zn))

    plt.figure(figsize=(10, 4))
    plt.plot(t_log, z_true,    "k", lw=2, label="истина")
    plt.plot(t_log, z_noisy,   "b.", ms=2, alpha=0.6, label="шум σ=0.02")
    plt.plot(t_log, z_delayed, "r", lw=1.5, label="шум + задержка 30 мс")
    plt.xlabel("t, с"); plt.ylabel("z, м")
    plt.title("Perception: истина vs шум vs задержка (управляемый полёт)")
    plt.grid(True); plt.legend()
    plt.tight_layout(); plt.savefig("../results/exp_perception.png", dpi=120); plt.show()


# ЭКСПЕРИМЕНТ 2: частота -> устойчивость (вариант 11: + достижение waypoints)

def exp2_frequency():
    print("\n=== Эксперимент 2: частота -> устойчивость (waypoints) ===")
    freqs = [1000, 500, 200, 100, 50, 20]
    rows, results = [], {}
    for f in freqs:
        r = run(freq_hz=f, sim_time=10.0, seed=42)
        results[f] = r
        status = "упал" if r["fell"] else "устойчив"
        fe = r.get("final_err", float("nan"))
        print(f"  {f:5d} Гц | {status:8s} | t_fail={r['t_fail']:.2f} с | "
              f"final_err={fe:.3f} м")
        rows.append((f, r["t_fail"], not r["fell"], fe))

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for f in freqs:
        r = results[f]
        ax[0].plot(r["t"], r["z"], label=f"{f} Гц")
        ax[1].plot(r["t"], r["err"], label=f"{f} Гц")
    ax[0].set_xlabel("t, с"); ax[0].set_ylabel("z, м")
    ax[0].set_title("Высота по частотам"); ax[0].grid(True); ax[0].legend(ncol=2)
    ax[1].set_xlabel("t, с"); ax[1].set_ylabel("ошибка до waypoint, м")
    ax[1].set_title("Ошибка траектории по частотам"); ax[1].grid(True); ax[1].legend(ncol=2)
    plt.tight_layout(); plt.savefig("../results/exp2_freq.png", dpi=120); plt.show()

    crit = next((f for f, _, ok, _ in rows if not ok), None)
    print(f"  Критическая частота (первое падение): {crit} Гц")
    return rows, crit


# ЭКСПЕРИМЕНТ 3: задержка -> устойчивость (500 Гц)

def exp3_delay():
    print("\n=== Эксперимент 3: задержка -> устойчивость (500 Гц) ===")
    delays_ms = [0, 5, 10, 20, 50, 100, 200]
    rows, results = [], {}
    for d in delays_ms:
        r = run(freq_hz=500, delay_s=d/1000.0, sim_time=10.0, seed=42)
        results[d] = r
        status = "упал" if r["fell"] else "устойчив"
        fe = r.get("final_err", float("nan"))
        print(f"  {d:4d} мс | {status:8s} | t_fail={r['t_fail']:.2f} с | "
              f"final_err={fe:.3f} м")
        rows.append((d, r["t_fail"], not r["fell"], fe))

    plt.figure(figsize=(10, 4))
    for d in delays_ms:
        r = results[d]
        plt.plot(r["t"], r["z"], label=f"{d} мс")
    plt.xlabel("t, с"); plt.ylabel("z, м")
    plt.title("Эксперимент 3: высота при разных задержках (500 Гц)")
    plt.grid(True); plt.legend(ncol=2)
    plt.tight_layout(); plt.savefig("../results/exp3_delay.png", dpi=120); plt.show()

    crit = next((d for d, _, ok, _ in rows if not ok), None)
    print(f"  Критическая задержка (первое падение): {crit} мс")
    return rows, crit


# ЭКСПЕРИМЕНТ 4: Fail-Operational

def exp4_fail_operational():
    print("\n=== Эксперимент 4: Fail-Operational (σ = 0.15, 500 Гц) ===")
    r0 = run(freq_hz=500, sigma=0.15, fail_detector=False, sim_time=10.0, seed=42)
    r1 = run(freq_hz=500, sigma=0.15, fail_detector=True,  sim_time=10.0, seed=42)
    print(f"  без детектора (Fail-Safe):       "
          f"{'упал' if r0['fell'] else 'устойчив'}, t={r0['t_fail']:.2f} с")
    print(f"  с детектором (Fail-Operational): "
          f"{'упал' if r1['fell'] else 'устойчив'}, t={r1['t_fail']:.2f} с")

    plt.figure(figsize=(10, 4))
    plt.plot(r0["t"], r0["z"], label="без детектора (Fail-Safe)", lw=2, alpha=0.8)
    plt.plot(r1["t"], r1["z"], label="с детектором (Fail-Operational)", lw=2, alpha=0.8)
    plt.xlabel("t, с"); plt.ylabel("z, м")
    plt.title("Эксперимент 4: Fail-Operational при σ=0.15")
    plt.grid(True); plt.legend()
    plt.tight_layout(); plt.savefig("../results/exp4_failop.png", dpi=120); plt.show()

    return (r0["t_fail"], r0["fell"]), (r1["t_fail"], r1["fell"])


# MAIN

if __name__ == "__main__":
    exp1_baseline()
    exp_perception()
    freq_rows,  crit_freq  = exp2_frequency()
    delay_rows, crit_delay = exp3_delay()
    (tf0, f0), (tf1, f1)   = exp4_fail_operational()

    print("\n=== СВОДНЫЕ ТАБЛИЦЫ (вариант 11) ===")

    print("\nЧастота | t_fail, с | устойчив? | final_err, м | комментарий")
    for f, tf, ok, fe in freq_rows:
        comment = ("как Atlas" if f == 1000 else
                   "как Unitree" if f == 500 else
                   "веб-«нормально»" if f == 200 else
                   "критическая" if f == crit_freq else "")
        print(f"{f:5d} Гц | {tf:8.2f}  | {'да' if ok else 'нет':9s} | "
              f"{fe:10.3f}   | {comment}")

    print("\nЗадержка | t_fail, с | устойчив? | final_err, м | комментарий")
    for d, tf, ok, fe in delay_rows:
        comment = ("критическая" if d == crit_delay else "")
        print(f"{d:4d} мс | {tf:8.2f}  | {'да' if ok else 'нет':9s} | "
              f"{fe:10.3f}   | {comment}")

    print("\nFail-Operational (σ=0.15):")
    print(f"  без детектора: {'упал' if f0 else 'устойчив'}, t={tf0:.2f}")
    print(f"  с детектором:  {'упал' if f1 else 'устойчив'}, t={tf1:.2f}")

    print("\nГотово. Графики: exp1_baseline.png, exp_perception.png, "
          "exp2_freq.png, exp3_delay.png, exp4_failop.png")