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
ft = 3 # 1: density filter, 2: sensitivity filter, 3: heaviside
E0, Emin, nu = 1.0, 1e-9, 0.3

# Taichi Fields
x = ti.field(dtype=ti.f32, shape=(nely, nelx))
xTilde = ti.field(dtype=ti.f32, shape=(nely, nelx))
xPhys = ti.field(dtype=ti.f32, shape=(nely, nelx))
x_old_field = ti.field(dtype=ti.f32, shape=(nely, nelx))
dc = ti.field(dtype=ti.f32, shape=(nely, nelx))
dv = ti.field(dtype=ti.f32, shape=(nely, nelx))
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
    A11 = ti.Matrix([[12, 3, -6, -3], [3, 12, 3, 0], [-6, 3, 12, -3], [-3, 0, -3, 12]])
    A12 = ti.Matrix([[-6, -3, 0, 3], [-3, -6, -3, -6], [0, -3, -6, 3], [3, -6, 3, -6]])
    B11 = ti.Matrix([[-4, 3, -2, 9], [3, -4, -9, 4], [-2, -9, -4, -3], [9, 4, -3, -4]])
    B12 = ti.Matrix([[2, -3, 4, -9], [-3, 2, 9, -2], [4, 9, 2, 3], [-9, -2, 3, 2]])
    K_full = ti.Matrix.zero(ti.f32, 8, 8)
    for i, j in ti.static(ti.ndrange(4, 4)):
        K_full[i, j], K_full[i, j+4] = A11[i, j] + nu * B11[i, j], A12[i, j] + nu * B12[i, j]
        K_full[i+4, j], K_full[i+4, j+4] = A12[j, i] + nu * B12[j, i], A11[i, j] + nu * B11[i, j]
    factor = 1.0 / (1.0 - nu**2) / 24.0
    for i, j in ti.static(ti.ndrange(8, 8)): KE[i, j] = K_full[i, j] * factor

@ti.kernel
def assemble_sK(penal: ti.f32, E0: ti.f32, Emin: ti.f32):
    for i, j in xPhys:
        weight = Emin + (xPhys[i, j]**penal) * (E0 - Emin)
        for r, c in ti.static(ti.ndrange(8, 8)):
            sK[(j * nely + i) * 64 + r * 8 + c] = weight * KE[r, c]

@ti.kernel
def compute_ce_and_dc(penal: ti.f32, E0: ti.f32, Emin: ti.f32):
    for i, j in xPhys:
        edof = get_edof(i, j)
        u_e = ti.Vector([u_field[edof[k]] for k in range(8)])
        ke_mat = ti.Matrix.zero(ti.f32, 8, 8)
        for r, c in ti.static(ti.ndrange(8, 8)): ke_mat[r, c] = KE[r, c]
        c_val = u_e.dot(ke_mat @ u_e)
        ce[i, j] = c_val
        dc[i, j] = -penal * (E0 - Emin) * (xPhys[i, j]**(penal - 1)) * c_val

@ti.kernel
def update_xphys_heaviside(beta: ti.f32):
    for i, j in xPhys:
        xPhys[i, j] = 1.0 - ti.exp(-beta * xTilde[i, j]) + xTilde[i, j] * ti.exp(-beta)

@ti.kernel
def compute_dx_heaviside(beta: ti.f32, dx_field: ti.template()):
    for i, j in xPhys:
        dx_field[i, j] = beta * ti.exp(-beta * xTilde[i, j]) + ti.exp(-beta)

@ti.kernel
def compute_vol_for_oc(lmid: ti.f32, move: ti.f32, dv_field: ti.template(), dc_field: ti.template(), beta: ti.f32) -> ti.f32:
    # We need to simulate the mapping from x -> xnew -> xTilde -> xPhys to get volume
    # This kernel is hard to implement with H matrix multiply inside.
    # We'll use a simpler bisection or keep it in Taichi if we can.
    # Actually, bisection on xPhys is usually done by assuming xnew is updated.
    # Let's update a temporary x_temp field.
    total_vol = 0.0
    # In top110: xnew = max(0,max(x-move,min(1,min(x+move,x.*sqrt(-dc./dv/lmid)))));
    # xTilde(:) = (H*xnew(:))./Hs; xPhys = 1-exp(-beta*xTilde)+xTilde*exp(-beta);
    # To do this correctly in a kernel, we'd need another field and another pass.
    for i, j in x:
        x_val = x_old_field[i, j]
        step = x_val * ti.sqrt(-dc_field[i, j] / dv_field[i, j] / lmid)
        x[i, j] = max(0.001, max(x_val - move, min(1.0, min(x_val + move, step))))
    return 0.0 # Placeholder, we'll use numpy for the volume check to be safe and correct

@ti.kernel
def finalize_x(lmid: ti.f32, move: ti.f32, dv_field: ti.template(), dc_field: ti.template()):
    for i, j in x:
        x_val = x_old_field[i, j]
        step = x_val * ti.sqrt(-dc_field[i, j] / dv_field[i, j] / lmid)
        x[i, j] = max(0.001, max(x_val - move, min(1.0, min(x_val + move, step))))

if __name__ == "__main__":
    init_KE()
    x.fill(volfrac)
    beta = 1.0
    # Initialization of xPhys/xTilde
    xTilde.from_numpy(x.to_numpy())
    update_xphys_heaviside(beta)

    ndof = 2 * (nelx + 1) * (nely + 1)
    edofMat = np.zeros((nelx * nely, 8), dtype=int)
    for j in range(nelx):
        for i in range(nely):
            n1, n2 = j * (nely + 1) + i, (j + 1) * (nely + 1) + i
            edofMat[j * nely + i, :] = [2*n1, 2*n1+1, 2*n2, 2*n2+1, 2*n2+2, 2*n2+3, 2*n1+2, 2*n1+3]
    iK, jK = np.kron(edofMat, np.ones((8, 1))).flatten(), np.kron(edofMat, np.ones((1, 8))).flatten()

    # Filter matrix H
    n_entries = nelx * nely * (2 * int(np.ceil(rmin) - 1) + 1)**2
    iH, jH, sH = np.zeros(n_entries), np.zeros(n_entries), np.zeros(n_entries)
    k = 0
    for i1 in range(nelx):
        for j1 in range(nely):
            e1 = i1 * nely + j1
            for i2 in range(max(i1 - int(np.ceil(rmin) - 1), 0), min(i1 + int(np.ceil(rmin) - 1) + 1, nelx)):
                for j2 in range(max(j1 - int(np.ceil(rmin) - 1), 0), min(j1 + int(np.ceil(rmin) - 1) + 1, nely)):
                    e2 = i2 * nely + j2
                    dist = np.sqrt((i1 - i2)**2 + (j1 - j2)**2)
                    if dist < rmin:
                        iH[k], jH[k], sH[k], k = e1, e2, rmin - dist, k + 1
    H = csr_matrix((sH[:k], (iH[:k], jH[:k])), shape=(nelx * nely, nelx * nely))
    Hs = np.array(H.sum(axis=1))

    loop, loopbeta, change = 0, 0, 1.0
    while change > 0.01 and loop < 200:
        loop += 1; loopbeta += 1
        xold = x.to_numpy(); x_old_field.from_numpy(xold)

        assemble_sK(penal, E0, Emin)
        K = csr_matrix((sK.to_numpy(), (iK, jK)), shape=(ndof, ndof))
        F = np.zeros(ndof); F[1] = -1.0
        fixed = np.union1d(np.arange(0, 2*(nely+1), 2), [2*(nelx+1)*(nely+1)-1])
        free = np.setdiff1d(np.arange(ndof), fixed)
        U = np.zeros(ndof); U[free] = spsolve(K[free, :][:, free], F[free]); u_field.from_numpy(U.astype(np.float32))

        compute_ce_and_dc(penal, E0, Emin)
        dc_np, dv_np = dc.to_numpy().flatten(order='F'), np.ones(nelx * nely)

        if ft == 1:
            dc_filtered = (H @ (xold.flatten(order='F') * dc_np)) / Hs.flatten() / np.maximum(1e-3, xold.flatten(order='F'))
            dc.from_numpy(dc_filtered.reshape((nely, nelx), order='F'))
            dv_field = ti.field(ti.f32, shape=(nely, nelx)); dv_field.fill(1.0)
            dc_taichi = dc
        elif ft == 3:
            dx_field = ti.field(ti.f32, shape=(nely, nelx)); compute_dx_heaviside(beta, dx_field)
            dx_np = dx_field.to_numpy().flatten(order='F')
            dc_filtered = (H @ (dc_np * dx_np / Hs.flatten()))
            dv_filtered = (H @ (dv_np * dx_np / Hs.flatten()))
            dc_field = ti.field(ti.f32, shape=(nely, nelx)); dc_field.from_numpy(dc_filtered.reshape((nely, nelx), order='F'))
            dv_field = ti.field(ti.f32, shape=(nely, nelx)); dv_field.from_numpy(dv_filtered.reshape((nely, nelx), order='F'))
            dc_taichi = dc_field

        l1, l2, move = 0.0, 1e9, 0.2
        while (l2 - l1) / (l1 + l2 + 1e-10) > 1e-3:
            lmid = 0.5 * (l1 + l2)
            # Update x based on current lmid
            finalize_x(lmid, move, dv_field, dc_taichi)
            if ft == 3:
                xt_np = (H @ x.to_numpy().flatten(order='F')) / Hs.flatten()
                xp_np = 1.0 - np.exp(-beta * xt_np) + xt_np * np.exp(-beta)
                vol = np.sum(xp_np)
            else:
                vol = np.sum(x.to_numpy())

            if vol > volfrac * nelx * nely: l1 = lmid
            else: l2 = lmid

        if ft == 3:
            xTilde.from_numpy(((H @ x.to_numpy().flatten(order='F')) / Hs.flatten()).reshape((nely, nelx), order='F'))
            update_xphys_heaviside(beta)
        else: xPhys.from_numpy(x.to_numpy())

        change = np.max(np.abs(x.to_numpy() - xold))
        print(f"It.: {loop:4d} Obj.: {np.sum(ce.to_numpy()):10.4f} Vol.: {np.mean(xPhys.to_numpy()):6.3f} ch.: {change:6.3f}")

        if ft == 3 and beta < 512 and (loopbeta >= 50 or change <= 0.01):
            beta *= 2.0; loopbeta = 0; change = 1.0; print(f"Beta increased to {beta}")

    plt.imshow(1 - xPhys.to_numpy(), cmap='gray'); plt.axis('off'); plt.savefig('topology_heaviside.png')
