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
rmin = 3.0 # rmin > 2.5 required for top82
ft = 1 # 1: density filter, 2: sensitivity filter
E0, Emin, nu = 1.0, 1e-9, 0.3

# Taichi Fields
x = ti.field(dtype=ti.f32, shape=(nely, nelx))
xPhys = ti.field(dtype=ti.f32, shape=(nely, nelx))
x_old_field = ti.field(dtype=ti.f32, shape=(nely, nelx))
dc = ti.field(dtype=ti.f32, shape=(nely, nelx))
ce = ti.field(dtype=ti.f32, shape=(nely, nelx))
u_field = ti.field(dtype=ti.f32, shape=(2 * (nelx + 1) * (nely + 1)))
KE = ti.field(dtype=ti.f32, shape=(8, 8))
sK = ti.field(dtype=ti.f32, shape=(nelx * nely * 64))

# PDE Filter Specific
KEF = ti.field(dtype=ti.f32, shape=(4, 4))
sKF = ti.field(dtype=ti.f32, shape=(nelx * nely * 16))

@ti.func
def get_edof(i, j):
    n1 = j * (nely + 1) + i
    n2 = (j + 1) * (nely + 1) + i
    return ti.Vector([2*n1, 2*n1+1, 2*n2, 2*n2+1, 2*n2+2, 2*n2+3, 2*n1+2, 2*n1+3])

@ti.kernel
def init_KE():
    A11 = ti.Matrix([[12, 3, -6, -3], [3, 12, 3, 0], [-6, 3, 12, -3], [-3, 0, -3, 12]])
    A12 = ti.Matrix([[-6, -3, 0, 3], [-3, -6, -3, -6], [0, -3, -6, 3], [3, -6, 3, -6]])
    B11 = ti.Matrix([[-4, 3, -2, 9], [3, -4, -9, 4], [-2, -9, -4, -3], [9, 4, -3, -4]])
    B12 = ti.Matrix([[2, -3, 4, -9], [-3, 2, 9, -2], [4, 9, 2, 3], [-9, -2, 3, 2]])
    K_full = ti.Matrix.zero(ti.f32, 8, 8)
    for i, j in ti.static(ti.ndrange(4, 4)):
        K_full[i, j] = A11[i, j] + nu * B11[i, j]
        K_full[i, j+4] = A12[i, j] + nu * B12[j, i] # Adjusted for symmetric check
        K_full[i+4, j] = A12[j, i] + nu * B12[j, i]
        K_full[i+4, j+4] = A11[i, j] + nu * B11[i, j]
    factor = 1.0 / (1.0 - nu**2) / 24.0
    for i, j in ti.static(ti.ndrange(8, 8)):
        KE[i, j] = K_full[i, j] * factor

@ti.kernel
def init_KEF(rmin: ti.f32):
    Rmin = rmin / 2.0 / ti.sqrt(3.0)
    m1 = ti.Matrix([[4, -1, -2, -1], [-1, 4, -1, -2], [-2, -1, 4, -1], [-1, -2, -1, 4]])
    m2 = ti.Matrix([[4, 2, 1, 2], [2, 4, 2, 1], [1, 2, 4, 2], [2, 1, 2, 4]])
    for i, j in ti.static(ti.ndrange(4, 4)):
        KEF[i, j] = Rmin**2 * m1[i, j] / 6.0 + m2[i, j] / 36.0

@ti.kernel
def assemble_sK(penal: ti.f32, E0: ti.f32, Emin: ti.f32):
    for i, j in x:
        weight = Emin + (xPhys[i, j]**penal) * (E0 - Emin)
        for r, c in ti.static(ti.ndrange(8, 8)):
            sK[(j * nely + i) * 64 + r * 8 + c] = weight * KE[r, c]

@ti.kernel
def compute_ce_and_dc(penal: ti.f32, E0: ti.f32, Emin: ti.f32):
    for i, j in x:
        edof = get_edof(i, j)
        u_e = ti.Vector([u_field[edof[k]] for k in range(8)])
        ke_mat = ti.Matrix.zero(ti.f32, 8, 8)
        for r, c in ti.static(ti.ndrange(8, 8)): ke_mat[r, c] = KE[r, c]
        c_val = u_e.dot(ke_mat @ u_e)
        ce[i, j] = c_val
        dc[i, j] = -penal * (E0 - Emin) * (xPhys[i, j]**(penal - 1)) * c_val

@ti.kernel
def update_x_oc_temp(lmid: ti.f32, move: ti.f32, dv_val: ti.f32) -> ti.f32:
    total_vol = 0.0
    for i, j in x:
        x_val = x_old_field[i, j]
        step = x_val * ti.sqrt(-dc[i, j] / dv_val / lmid)
        x_new = max(0.001, max(x_val - move, min(1.0, min(x_val + move, step))))
        total_vol += x_new
    return total_vol

@ti.kernel
def finalize_x(lmid: ti.f32, move: ti.f32, dv_val: ti.f32):
    for i, j in x:
        x_val = x_old_field[i, j]
        step = x_val * ti.sqrt(-dc[i, j] / dv_val / lmid)
        x[i, j] = max(0.001, max(x_val - move, min(1.0, min(x_val + move, step))))

if __name__ == "__main__":
    init_KE()
    init_KEF(rmin)
    x.fill(volfrac)
    xPhys.fill(volfrac)

    ndof = 2 * (nelx + 1) * (nely + 1)
    # FEA sparsity pattern
    edofMat = np.zeros((nelx * nely, 8), dtype=int)
    for j in range(nelx):
        for i in range(nely):
            n1, n2 = j * (nely + 1) + i, (j + 1) * (nely + 1) + i
            edofMat[j * nely + i, :] = [2*n1, 2*n1+1, 2*n2, 2*n2+1, 2*n2+2, 2*n2+3, 2*n1+2, 2*n1+3]
    iK = np.kron(edofMat, np.ones((8, 1))).flatten()
    jK = np.kron(edofMat, np.ones((1, 8))).flatten()

    # PDE Filter sparsity pattern
    nodenrs = np.reshape(np.arange(1, (1+nelx)*(1+nely)+1), (1+nelx, 1+nely)).T
    edofVecF = np.reshape(nodenrs[:-1, :-1], (nelx * nely, 1))
    edofMatF = edofVecF + [0, nely + 1, nely + 2, 1] - 1
    iKF = np.kron(edofMatF, np.ones((4, 1))).flatten()
    jKF = np.kron(edofMatF, np.ones((1, 4))).flatten()
    sKF_vals = np.tile(KEF.to_numpy().flatten(), nelx * nely)
    KF = csr_matrix((sKF_vals, (iKF, jKF)), shape=((nelx+1)*(nely+1), (nelx+1)*(nely+1)))

    # TF matrix
    iTF = edofMatF.flatten()
    jTF = np.repeat(np.arange(nelx * nely), 4)
    TF = csr_matrix((np.ones(4 * nelx * nely) / 4, (iTF, jTF)), shape=((nelx+1)*(nely+1), nelx*nely))

    # Optimization loop
    loop, change = 0, 1.0
    while change > 0.01 and loop < 200:
        loop += 1
        xold = x.to_numpy()
        x_old_field.from_numpy(xold)

        # FEA
        assemble_sK(penal, E0, Emin)
        K = csr_matrix((sK.to_numpy(), (iK, jK)), shape=(ndof, ndof))
        F = np.zeros(ndof); F[1] = -1.0
        fixed = np.union1d(np.arange(0, 2*(nely+1), 2), [2*(nelx+1)*(nely+1)-1])
        free = np.setdiff1d(np.arange(ndof), fixed)
        U = np.zeros(ndof)
        U[free] = spsolve(K[free, :][:, free], F[free])
        u_field.from_numpy(U.astype(np.float32))

        # Sensitivities
        compute_ce_and_dc(penal, E0, Emin)
        dc_np = dc.to_numpy().flatten(order='F')
        dv_np = np.ones(nelx * nely)

        # PDE Filter
        if ft == 1:
            rhs = TF @ (dc_np * xPhys.to_numpy().flatten(order='F'))
            dc_filtered = (TF.T @ spsolve(KF, rhs)) / np.maximum(1e-3, xPhys.to_numpy().flatten(order='F'))
            dc.from_numpy(dc_filtered.reshape((nely, nelx), order='F'))
            dv_val = 1.0
        elif ft == 2:
            dc_filtered = (TF.T @ spsolve(KF, TF @ dc_np)).reshape((nely, nelx), order='F')
            dv_filtered = (TF.T @ spsolve(KF, TF @ dv_np)).reshape((nely, nelx), order='F')
            dc.from_numpy(dc_filtered)
            dv_field = ti.field(ti.f32, shape=(nely, nelx))
            dv_field.from_numpy(dv_filtered)

        # OC
        l1, l2, move = 0.0, 1e9, 0.2
        while (l2 - l1) / (l1 + l2 + 1e-10) > 1e-3:
            lmid = 0.5 * (l1 + l2)
            if ft == 1:
                vol = update_x_oc_temp(lmid, move, 1.0)
            else:
                # Need to use field dv
                # Simplified for now by passing average or making kernel generic
                # Actually let's use a constant for ft=1 and a field for ft=2
                # but update_x_oc_temp needs to handle it.
                # Redefining kernels to take field for dv
                vol = update_x_oc_field(lmid, move, dv_field)

            if vol > volfrac * nelx * nely: l1 = lmid
            else: l2 = lmid
        if ft == 1: finalize_x(lmid, move, 1.0)
        else: finalize_x_field(lmid, move, dv_field)

        if ft == 2:
            xPhys.from_numpy((TF.T @ spsolve(KF, TF @ x.to_numpy().flatten(order='F'))).reshape((nely, nelx), order='F'))
        else:
            xPhys.from_numpy(x.to_numpy())

        change = np.max(np.abs(x.to_numpy() - xold))
        print(f"It.: {loop:4d} Obj.: {np.sum(ce.to_numpy()):10.4f} ch.: {change:6.3f}")

    plt.imshow(1 - xPhys.to_numpy(), cmap='gray'); plt.axis('off'); plt.savefig('topology_pde.png')
