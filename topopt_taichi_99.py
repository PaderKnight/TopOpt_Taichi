import taichi as ti
import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.linalg import spsolve
import matplotlib.pyplot as plt

ti.init(arch=ti.cpu)

# Parameters
nelx, nely = 120, 40
volfrac = 0.5
penal = 3.0
rmin = 1.5
E0, Emin, nu = 1.0, 1e-9, 0.3

# Taichi Fields
x = ti.field(dtype=ti.f32, shape=(nely, nelx))
x_old_field = ti.field(dtype=ti.f32, shape=(nely, nelx))
dc = ti.field(dtype=ti.f32, shape=(nely, nelx))
ce = ti.field(dtype=ti.f32, shape=(nely, nelx))
u_field = ti.field(dtype=ti.f32, shape=(2 * (nelx + 1) * (nely + 1)))
KE = ti.field(dtype=ti.f32, shape=(8, 8))
sK = ti.field(dtype=ti.f32, shape=(nelx * nely * 64))

@ti.func
def get_edof(i, j):
    n1, n2 = j * (nely + 1) + i, (j + 1) * (nely + 1) + i
    return ti.Vector([2*n1, 2*n1+1, 2*n2, 2*n2+1, 2*n2+2, 2*n2+3, 2*n1+2, 2*n1+3])

@ti.kernel
def init_KE():
    k = ti.Vector([0.5 - nu/6.0, 0.125 + nu/8.0, -0.25 - nu/12.0, -0.125 + 3*nu/8.0,
                   -0.25 + nu/12.0, -0.125 - nu/8.0, nu/6.0, 0.125 - 3*nu/8.0])
    idx = ti.Matrix([[0,1,2,3,4,5,6,7], [1,0,7,6,5,4,3,2], [2,7,0,5,6,3,4,1], [3,6,5,0,7,2,1,4],
                     [4,5,6,7,0,1,2,3], [5,4,3,2,1,0,7,6], [6,3,4,1,2,7,0,5], [7,2,1,4,3,6,5,0]])
    factor = 1.0 / (1.0 - nu**2)
    for i, j in ti.static(ti.ndrange(8, 8)):
        KE[i, j] = k[idx[i, j]] * factor

@ti.kernel
def assemble_sK(penal: ti.f32):
    for i, j in x:
        weight = x[i, j]**penal
        for r, c in ti.static(ti.ndrange(8, 8)):
            sK[(j * nely + i) * 64 + r * 8 + c] = weight * KE[r, c]

@ti.kernel
def compute_ce_and_dc(penal: ti.f32):
    for i, j in x:
        edof = get_edof(i, j)
        u_e = ti.Vector([u_field[edof[k]] for k in range(8)])
        ke_mat = ti.Matrix.zero(ti.f32, 8, 8)
        for r, c in ti.static(ti.ndrange(8, 8)): ke_mat[r, c] = KE[r, c]
        c_val = u_e.dot(ke_mat @ u_e)
        ce[i, j] = c_val
        dc[i, j] = -penal * (x[i, j]**(penal - 1)) * c_val

@ti.kernel
def apply_filter(rmin: ti.f32):
    for i, j in x:
        s_val = 0.0
        weight_sum = 0.0
        rmin_int = ti.i32(ti.ceil(rmin))
        for ii in range(max(0, i - rmin_int), min(nely, i + rmin_int + 1)):
            for jj in range(max(0, j - rmin_int), min(nelx, j + rmin_int + 1)):
                dist = ti.sqrt(ti.f32((i - ii)**2 + (j - jj)**2))
                weight = max(0.0, rmin - dist)
                s_val += weight * x[ii, jj] * dc[ii, jj]
                weight_sum += weight
        dc[i, j] = s_val / (x[i, j] * weight_sum)

@ti.kernel
def update_x_oc_temp(lmid: ti.f32, move: ti.f32) -> ti.f32:
    total_vol = 0.0
    for i, j in x:
        x_val = x_old_field[i, j]
        step = x_val * ti.sqrt(-dc[i, j] / lmid)
        x_new = max(0.001, max(x_val - move, min(1.0, min(x_val + move, step))))
        total_vol += x_new
    return total_vol

@ti.kernel
def finalize_x(lmid: ti.f32, move: ti.f32):
    for i, j in x:
        x_val = x_old_field[i, j]
        step = x_val * ti.sqrt(-dc[i, j] / lmid)
        x[i, j] = max(0.001, max(x_val - move, min(1.0, min(x_val + move, step))))

if __name__ == "__main__":
    init_KE()
    x.fill(volfrac)
    ndof = 2 * (nelx + 1) * (nely + 1)
    edofMat = np.zeros((nelx * nely, 8), dtype=int)
    for j in range(nelx):
        for i in range(nely):
            n1, n2 = j * (nely + 1) + i, (j + 1) * (nely + 1) + i
            edofMat[j * nely + i, :] = [2*n1, 2*n1+1, 2*n2, 2*n2+1, 2*n2+2, 2*n2+3, 2*n1+2, 2*n1+3]
    iK, jK = np.kron(edofMat, np.ones((8, 1))).flatten(), np.kron(edofMat, np.ones((1, 8))).flatten()

    loop, change = 0, 1.0
    while change > 0.01 and loop < 200:
        loop += 1
        xold = x.to_numpy(); x_old_field.from_numpy(xold)
        assemble_sK(penal)
        K = csr_matrix((sK.to_numpy(), (iK, jK)), shape=(ndof, ndof))
        F = np.zeros(ndof); F[1] = -1.0
        fixed = np.union1d(np.arange(0, 2*(nely+1), 2), [2*(nelx+1)*(nely+1)-1])
        free = np.setdiff1d(np.arange(ndof), fixed)
        U = np.zeros(ndof); U[free] = spsolve(K[free, :][:, free], F[free]); u_field.from_numpy(U.astype(np.float32))
        compute_ce_and_dc(penal)
        apply_filter(rmin)
        l1, l2, move = 0, 1e9, 0.2
        lmid = 0.0
        while (l2 - l1) > 1e-4:
            lmid = 0.5 * (l1 + l2)
            vol = update_x_oc_temp(lmid, move)
            if vol > volfrac * nelx * nely: l1 = lmid
            else: l2 = lmid
        finalize_x(lmid, move)
        change = np.max(np.abs(x.to_numpy() - xold))
        print(f"It.: {loop:4d} Obj.: {np.sum(ce.to_numpy()):10.4f} Vol.: {np.mean(x.to_numpy()):6.3f} ch.: {change:6.3f}")

    plt.imshow(1 - x.to_numpy(), cmap='gray'); plt.axis('off'); plt.savefig('topology_99.png')
