# %%
import casadi as ca
import numpy as np
import matplotlib.pyplot as plt
import time

start_time = time.time()

# =====================================================
# Parameters
# =====================================================

T = 30.0
N = 600
dt = T / N

oracle = 1
a_max = 1.0
jerk = 2.0

if oracle:
    t = [0, 10]
    a = [0, 0, a_max, a_max, 0.0, 0.0]
else:
    t = [0]
    a = [0, a_max, a_max, 0.0, 0.0]
t = np.append(t, t[-1]+a_max/jerk)
t = np.append(t, t[-1]+5.0)
t = np.append(t, t[-1]+a_max/jerk)
t = np.append(t, t[-1]+5.0)
a_ref = np.interp(np.linspace(0, T, N), t, a)

# x0 = np.load("x0.npy")

g = 9.81
deg2rad = np.pi / 180.0

# =====================================================
# Optimization variables
# =====================================================

opti = ca.Opti()

X = opti.variable(4, N + 1)
U = opti.variable(2, N)

x1 = X[0, :]
x2 = X[1, :]
x3 = X[2, :]
x4 = X[3, :]

u1 = U[0, :]
u2 = U[1, :]

pos0 = opti.variable()

# =====================================================
# Objective
# =====================================================

q_a = 1.0
q_x = 0.0 # Introduce cost to get washout
r_u1 = 0.0
r_u2 = 0.01
q_v = 0.0 # Small cost to get 2nd order HP behaviour similar with step input
r_w = 0.01 # Small cost on tilt rate to use full length of linear track

J = 0

for k in range(N):

    # a = u1[k] - g * ca.sin(deg2rad * x3[k])
    a = u1[k] - g * deg2rad * x3[k] # Linearize to make it a QP

    e = a - a_ref[k]

    J += (
        q_a * e**2
        + q_x * x1[k]**2
        + q_v * x2[k]**2
        + r_u1 * u1[k]**2
        + r_w * x4[k]**2
        + r_u2 * u2[k]**2
    ) * dt

opti.minimize(J)

# =====================================================
# Dynamics (Multiple Shooting)
# =====================================================

for k in range(N):
  
  xdot = ca.vertcat(
    x2[k],
    u1[k],
    x4[k],
    u2[k]
  )

  xnext = X[:, k] + dt * xdot

  opti.subject_to(X[:, k + 1] == xnext)

# Terminal constraints

opti.subject_to(X[0, N] == pos0)
opti.subject_to(X[1, N] == 0)
opti.subject_to(U[0, N-1] == 0)
opti.subject_to(X[2, N] == 0)
opti.subject_to(X[3, N] == 0)
opti.subject_to(U[1, N-1] == 0)

# =====================================================
# Initial condition
# =====================================================

opti.subject_to(X[0, 0] == pos0)
opti.subject_to(X[1, 0] == 0.0)
opti.subject_to(X[2, 0] == 0.0)
opti.subject_to(X[3, 0] == 0.0)

# =====================================================
# Input constraints
# =====================================================

opti.subject_to(opti.bounded(-8, u1, 8)) # m/s2
opti.subject_to(opti.bounded(-8, u2, 8)) # deg/s2

# =====================================================
# State constraints
# =====================================================

opti.subject_to(opti.bounded(-2.5, x1, 2.5)) # platform pos
opti.subject_to(opti.bounded(-9.0, x3, 9.0)) # deg
opti.subject_to(opti.bounded(-3.0, x4, 3.0)) # deg/s

# =====================================================
# Initial guesses
# =====================================================
opti.set_initial(U, 0)
opti.set_initial(X, 0)

# =====================================================
# Solver
# =====================================================

opts = {
    "ipopt.print_level": 3,
    # "print_iteration": True,
    "print_time": False
}

opti.solver("ipopt", opts)
# opti.solver("qrsqp", opts)

t0 = time.time()
sol = opti.solve()
t1 = time.time()
print("Elapsed time for opti.solve() = ", t1-t0)

# =====================================================
# Extract solution
# =====================================================

t = np.linspace(0, T, N + 1)

x_sol = sol.value(X)
u_sol = sol.value(U)

a_sol = (
    u_sol[0, :]
    - g * np.sin(deg2rad * x_sol[2, :-1])
)

a_sled = u_sol[0,:]
p_sled = x_sol[0,:]
v_sled = x_sol[1,:]
theta = x_sol[2,:]

# =====================================================
# Plot
# =====================================================
plt.figure(figsize=(10, 8))

plt.subplot(6, 1, 1)
plt.plot(t, p_sled)
plt.ylabel("x1")
plt.grid(True)

plt.subplot(6, 1, 2)
plt.plot(t, theta)
plt.ylabel("x3 [deg]")
plt.grid(True)

plt.subplot(6, 1, 3)
plt.plot(t, x_sol[3, :])
plt.ylabel("x4 [deg/s]")
plt.grid(True)

plt.subplot(6, 1, 4)
plt.plot(t[:-1], a_sled)
plt.ylabel("u1")
plt.grid(True)

plt.subplot(6, 1, 5)
plt.plot(t[:-1], u_sol[1, :])
plt.ylabel("u2")
plt.grid(True)

plt.subplot(6, 1, 6)
plt.plot(t[:-1], a_sol)
plt.plot(np.arange(N) * dt, a_ref, "r--", linewidth=2)
plt.ylabel("a")
plt.xlabel("Time [s]")
plt.grid(True)

plt.tight_layout()
plt.show()

fig = plt.figure(figsize=(10,8))
axs = fig.subplots(5,1)
axs[0].plot(t, p_sled)
axs[0].set_ylabel("Sled pos [m]")
# axs[0].set_ylim([-3.5, 3.5])
axs[1].plot(t, v_sled)
axs[1].set_ylabel("Sled vel [m/s]")
axs[1].set_ylim([-3, 3])
axs[2].plot(t, theta)
axs[2].set_ylabel("Pitch [deg]")
axs[3].plot(t[:-1], a_sled)
axs[3].set_ylabel("Sled acc [m/s/s]")
# axs[3].set_ylim([-1.1, 1])
axs[4].plot(t[:-1], a_sol, label="Simulator")
axs[4].plot(np.arange(N) * dt, a_ref, "r--", linewidth=2, label="Vehicle")
axs[4].set_ylabel("Spec for [m/s/s]")
axs[4].legend()
axs[4].set_xlabel("Time [s]")

fig.savefig("motion_cues.pdf", format="pdf")

print("Objective =", sol.value(J))
print("Elapsed time = ", np.round(time.time() - start_time, 2))

# %% Write optimal motion cues to file 
n_pad = int(40 / dt)

df = np.column_stack([
    np.concatenate([np.zeros(n_pad), a_ref]),
    np.concatenate([np.full(n_pad, p_sled[0]), p_sled[:-1]]),
    np.concatenate([np.zeros(n_pad), v_sled[:-1]]),
    np.concatenate([np.zeros(n_pad), a_sled]),
    np.concatenate([np.zeros(n_pad), theta[:-1]*deg2rad])
])

t_new = np.arange(len(df)) * dt

df = np.column_stack([t_new, df])

np.savetxt(
    "motion_cues.csv",
    df,
    delimiter=",",
    header="t,a_ref,p_sled,v_sled,a_sled,theta",
    comments="",
    fmt="%.6f"
)
