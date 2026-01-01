import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# --- PAGE CONFIG ---
st.set_page_config(page_title="Alkali Zeeman Solver", layout="wide")

# --- PRECISION DATA ---
DATA = {
    'Li6':   {'I': 1,   'gI': -0.000447654, 'As': 152.1373,   'Ap': -1.155,    'Bp': -0.10,    'gJs': 2.002301, 'gJp': 1.334},
    'Li7':   {'I': 1.5, 'gI': -0.001182213, 'As': 401.75204,  'Ap': -3.055,    'Bp': -0.22,    'gJs': 2.002301, 'gJp': 1.334},
    'Na23':  {'I': 1.5, 'gI': -0.000804611, 'As': 885.81306,  'Ap': 18.534,    'Bp': 2.72,     'gJs': 2.002296, 'gJp': 1.334},
    'K39':   {'I': 1.5, 'gI': -0.000141935, 'As': 230.85986,  'Ap': 6.093,     'Bp': 2.78,     'gJs': 2.002294, 'gJp': 1.334},
    'K40':   {'I': 4,   'gI': 0.000297032,  'As': -285.7308,  'Ap': -7.585,    'Bp': -7.14,    'gJs': 2.002294, 'gJp': 1.334},
    'K41':   {'I': 1.5, 'gI': -0.000077906, 'As': 127.00693,  'Ap': 3.363,     'Bp': 3.35,     'gJs': 2.002294, 'gJp': 1.334},
    'Rb85':  {'I': 2.5, 'gI': -0.000293640, 'As': 1011.91081, 'Ap': 25.002,    'Bp': 25.79,    'gJs': 2.002331, 'gJp': 1.3362},
    'Rb87':  {'I': 1.5, 'gI': -0.000995141, 'As': 3417.34130, 'Ap': 84.7185,   'Bp': 12.4965,  'gJs': 2.002331, 'gJp': 1.3362},
    'Cs133': {'I': 3.5, 'gI': -0.000398854, 'As': 2298.15794, 'Ap': 50.28827,  'Bp': -0.4934,  'gJs': 2.002319, 'gJp': 1.3341}
}

UB = 1.39962449  # MHz/Gauss

# --- CALCULATION ENGINE ---
def solve_hamiltonian(atom, B_field, state='S1/2'):
    d = DATA[atom]
    I, gI = d['I'], d['gI']
    J, gJ, A, B_hfs = (0.5, d['gJs'], d['As'], 0) if state == 'S1/2' else (1.5, d['gJp'], d['Ap'], d['Bp'])
        
    dim_J, dim_I = int(2*J + 1), int(2*I + 1)
    dim = dim_J * dim_I
    H = np.zeros((dim, dim), dtype=complex)
    
    mJ_vals = np.linspace(-J, J, dim_J)
    mI_vals = np.linspace(-I, I, dim_I)
    basis = [(mj, mi) for mj in mJ_vals for mi in mI_vals]

    for i in range(dim):
        mj1, mi1 = basis[i]
        for j in range(dim):
            mj2, mi2 = basis[j]
            if i == j: H[i, j] += UB * (gJ * mj1 + gI * mi1) * B_field
            if i == j: H[i, j] += A * mi1 * mj1
            elif mi2 == mi1 + 1 and mj2 == mj1 - 1:
                H[i, j] += 0.5 * A * np.sqrt((I-mi1)*(I+mi1+1)*(J+mj1)*(J-mj1+1))
            elif mi2 == mi1 - 1 and mj2 == mj1 + 1:
                H[i, j] += 0.5 * A * np.sqrt((I+mi1)*(I-mi1+1)*(J-mj1)*(J+mj1+1))
            if B_hfs != 0 and J == 1.5 and i == j:
                num = 3*(mi1*mj1)**2 + 1.5*(mi1*mj1) - I*(I+1)*J*(J+1)
                den = 2*I*(2*I-1)*J*(2*J-1)
                H[i, j] += B_hfs * (num / den)
    
    return np.linalg.eigvalsh(H)

# --- APP UI ---
st.title("⚛️ Alkali Zeeman Precision Solver")
st.sidebar.header("Settings")

atom_choice = st.sidebar.selectbox("Select Atom", list(DATA.keys()), index=8)
target_B = st.sidebar.number_input("Target Magnetic Field (Gauss)", value=100.0, step=0.1, format="%.4f")
max_plot_B = st.sidebar.slider("Plotting Range (Gauss)", 10, 2000, 1000)

# Main Calculation
B_range = np.linspace(0, max_plot_B, 150)
s_plot = [solve_hamiltonian(atom_choice, b, 'S1/2') for b in B_range]
p_plot = [solve_hamiltonian(atom_choice, b, 'P3/2') for b in B_range]

# Plotting
FS_TITLE, FS_LABEL, FS_TICK = 20, 16, 14
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

ax1.plot(B_range, s_plot, color='blue', alpha=0.6)
ax1.set_title(f"{atom_choice} $S_{{1/2}}$ (Ground State)", fontsize=FS_TITLE)
ax1.set_ylabel("Energy Shift (MHz)", fontsize=FS_LABEL)

ax2.plot(B_range, p_plot, color='red', alpha=0.6)
ax2.set_title(f"{atom_choice} $P_{{3/2}}$ ($D_2$ Line)", fontsize=FS_TITLE)

for ax in [ax1, ax2]:
    ax.set_xlabel("Magnetic Field B (Gauss)", fontsize=FS_LABEL)
    ax.tick_params(labelsize=FS_TICK)
    ax.grid(True, linestyle=':', alpha=0.7)
    ax.axvline(x=target_B, color='black', linestyle='--', alpha=0.5)

st.pyplot(fig)

# Precise Table
st.header(f"Precise Energy Levels at {target_B} G")
s_precise = np.sort(solve_hamiltonian(atom_choice, target_B, 'S1/2'))
p_precise = np.sort(solve_hamiltonian(atom_choice, target_B, 'P3/2'))

# Pad arrays to match length for DataFrame
max_len = max(len(s_precise), len(p_precise))
s_col = list(s_precise) + [None]*(max_len - len(s_precise))
p_col = list(p_precise) + [None]*(max_len - len(p_precise))

df = pd.DataFrame({
    "Level #": range(1, max_len + 1),
    "S1/2 Shift (MHz)": s_col,
    "P3/2 Shift (MHz)": p_col
})

st.dataframe(df.style.format({
    "S1/2 Shift (MHz)": "{:.6f}",
    "P3/2 Shift (MHz)": "{:.6f}"
}), use_container_width=True)

st.info("Precision Note: Shifts are calculated using matrix diagonalization of the $H_{hfs} + H_Z$ Hamiltonian. Accuracy is limited by the precision of experimental $A$ and $B$ constants.")
