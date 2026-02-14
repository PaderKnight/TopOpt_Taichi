import taichi as ti
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
import matplotlib.pyplot as plt
import time

ti.init(arch=ti.cpu)

# Topology Optimization Parameters
nelx = 120
nely = 40
volfrac = 0.5
penal = 3.0
rmin = 1.5
E0 = 1.0
Emin = 1e-9
nu = 0.3

# Taichi Fields
x = ti.field(dtype=ti.f32, shape=(nely, nelx))
xPhys = ti.field(dtype=ti.f32, shape=(nely, nelx))
x_old_field = ti.field(dtype=ti.f32, shape=(nely, nelx))
dc = ti.field(dtype=ti.f32, shape=(nely, nelx))
ce = ti.field(dtype=ti.f32, shape=(nely, nelx))
u_field = ti.field(dtype=ti.f32, shape=(2 * (nelx + 1) * (nely + 1)))
KE = ti.field(dtype=ti.f32, shape=(8, 8))
sK = ti.field(dtype=ti.f32, shape=(nelx * nely * 64))

@ti.func
def get_edof(i, j):
    # i: row (y), j: col (x)
    # Node ordering: TL, TR, BR, BL
    n1 = j * (nely + 1) + i
    n2 = (j + 1) * (nely + 1) + i
    # n1: TL, n2: TR, n2+1: BR, n1+1: BL
    return ti.Vector([2*n1, 2*n1+1, 2*n2, 2*n2+1, 2*n2+2, 2*n2+3, 2*n1+2, 2*n1+3])

@ti.kernel
def init_KE():
    # From top88.m
    A11 = ti.Matrix([[12, 3, -6, -3], [3, 12, 3, 0], [-6, 3, 12, -3], [-3, 0, -3, 12]])
    A12 = ti.Matrix([[-6, -3, 0, 3], [-3, -6, -3, -6], [0, -3, -6, 3], [3, -6, 3, -6]])
    B11 = ti.Matrix([[-4, 3, -2, 9], [3, -4, -9, 4], [-2, -9, -4, -3], [9, 4, -3, -4]])
    B12 = ti.Matrix([[2, -3, 4, -9], [-3, 2, 9, -2], [4, 9, 2, 3], [-9, -2, 3, 2]])

    K_full = ti.Matrix.zero(ti.f32, 8, 8)
    for i, j in ti.static(ti.ndrange(4, 4)):
        K_full[i, j] = A11[i, j] + nu * B11[i, j]
        K_full[i, j+4] = A12[i, j] + nu * B12[i, j]
        K_full[i+4, j] = A12[j, i] + nu * B12[j, i]
        K_full[i+4, j+4] = A11[i, j] + nu * B11[i, j]

    factor = 1.0 / (1.0 - nu**2) / 24.0
    for i, j in ti.static(ti.ndrange(8, 8)):
        KE[i, j] = K_full[i, j] * factor

@ti.kernel
def init_x(volfrac: ti.f32):
    for i, j in x:
        x[i, j] = volfrac
        xPhys[i, j] = volfrac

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
        u_e = ti.Vector([u_field[edof[0]], u_field[edof[1]], u_field[edof[2]], u_field[edof[3]],
                         u_field[edof[4]], u_field[edof[5]], u_field[edof[6]], u_field[edof[7]]])

        ke_mat = ti.Matrix.zero(ti.f32, 8, 8)
        for r, c in ti.static(ti.ndrange(8, 8)):
            ke_mat[r, c] = KE[r, c]

        c_val = u_e.dot(ke_mat @ u_e)
        ce[i, j] = c_val
        dc[i, j] = -penal * (E0 - Emin) * (xPhys[i, j]**(penal - 1)) * c_val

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
        dc[i, j] = s_val / (max(1e-3, x[i, j]) * weight_sum)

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
        x_new = max(0.001, max(x_val - move, min(1.0, min(x_val + move, step))))
        x[i, j] = x_new
        xPhys[i, j] = x_new

def solve_fea(iK, jK):
    assemble_sK(penal, E0, Emin)
    K = coo_matrix((sK.to_numpy(), (iK, jK)), shape=(ndof, ndof)).tocsr()
    # Boundary conditions (Half MBB beam)
    # Loads
    F = np.zeros(ndof)
    F[1] = -1.0
    # Supports
    fixeddofs = np.union1d(np.arange(0, 2*(nely+1), 2), np.array([2*(nelx+1)*(nely+1)-1]))
    freedofs = np.setdiff1d(np.arange(ndof), fixeddofs)

    # Solve
    U_free = spsolve(K[freedofs, :][:, freedofs], F[freedofs])
    U_numpy = np.zeros(ndof)
    U_numpy[freedofs] = U_free
    u_field.from_numpy(U_numpy.astype(np.float32))

if __name__ == "__main__":
    # Precompute iK and jK
    ndof = 2 * (nelx + 1) * (nely + 1)

    # Generate edofMat
    edofMat = np.zeros((nelx * nely, 8), dtype=int)
    for j in range(nelx):
        for i in range(nely):
            n1 = j * (nely + 1) + i
            n2 = (j + 1) * (nely + 1) + i
            edofMat[j * nely + i, :] = [2*n1, 2*n1+1, 2*n2, 2*n2+1, 2*n2+2, 2*n2+3, 2*n1+2, 2*n1+3]

    iK = np.kron(edofMat, np.ones((8, 1))).flatten()
    jK = np.kron(edofMat, np.ones((1, 8))).flatten()

    init_KE()
    init_x(volfrac)

    # Optimization Loop
    change = 1.0
    loop = 0
    while change > 0.01 and loop < 200:
        loop += 1
        xold = x.to_numpy()
        x_old_field.from_numpy(xold)

        solve_fea(iK, jK)
        compute_ce_and_dc(penal, E0, Emin)
        apply_filter(rmin)

        # OC Update
        l1, l2, move = 0.0, 1e9, 0.2
        lmid = 0.0
        while (l2 - l1) / (l1 + l2 + 1e-10) > 1e-3:
            lmid = 0.5 * (l2 + l1)
            total_vol = update_x_oc_temp(lmid, move)
            if total_vol > volfrac * nelx * nely:
                l1 = lmid
            else:
                l2 = lmid
        finalize_x(lmid, move)

        change = np.max(np.abs(x.to_numpy() - xold))
        obj = np.sum((Emin + xPhys.to_numpy()**penal * (E0 - Emin)) * ce.to_numpy())
        print(f"It.: {loop:4d} Obj.: {obj:10.4f} Vol.: {total_vol/(nelx*nely):6.3f} ch.: {change:6.3f}")

    # Plot results
    plt.imshow(1 - xPhys.to_numpy(), cmap='gray')
    plt.axis('equal')
    plt.axis('off')
    plt.savefig('topology.png')
    print("Optimization finished. Result saved to topology.png")
