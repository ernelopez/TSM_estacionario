import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# Configuración de la página
# ==========================================
st.set_page_config(page_title="TSM Estacionario", layout="wide")
st.title("Simulación TSM para el Problema Estacionario")

# ==========================================
# 1. Barra lateral: Parámetros
# ==========================================
st.sidebar.header("Parámetros Físicos")
sigma = st.sidebar.number_input("σ (difracción)", value=1.0, step=0.1)
nu = st.sidebar.number_input("ν (respuesta elástica)", value=1.0, step=0.1)
q = st.sidebar.number_input("q (pre-tilting)", value=1.0, step=0.1)
gamma = st.sidebar.number_input("γ (acoplamiento)", value=1.0, step=0.1)

st.sidebar.header("Dominio")
R = st.sidebar.number_input("R (radio del dominio)", value=1.0, step=0.1)
N = st.sidebar.number_input("N (puntos de malla)", value=63, step=2, min_value=5)

st.sidebar.header("Tiempo")
t_total = st.sidebar.number_input("Tiempo final", value=1e-6, format="%.1e")
dt = st.sidebar.number_input("Paso de tiempo (dt)", value=1e-10, format="%.1e")

st.sidebar.header("Condiciones Iniciales")
amp_v = st.sidebar.number_input("Amplitud de v", value=1.0, step=0.1)
ancho_v = st.sidebar.number_input("Ancho de v", value=0.5, step=0.1)
amp_phi = st.sidebar.number_input("Amplitud de φ (negativa)", value=-0.1, step=0.1)
ancho_phi = st.sidebar.number_input("Ancho de φ", value=0.5, step=0.1)

# Botón para ejecutar
run_button = st.sidebar.button("Ejecutar Simulación")

# ==========================================
# 2. Pestañas
# ==========================================
tab_teoria, tab_simulacion = st.tabs(["📖 Teoría", "🖥️ Simulación"])

# ------------------------------------------
# Pestaña de Teoría
# ------------------------------------------
with tab_teoria:
    st.header("El Problema Estacionario")
    st.markdown(r"""
    Buscamos soluciones estacionarias del sistema acoplado Schrödinger-Elíptico:

    $$
    0 = \frac{1}{2}\sigma \nabla^2 v + 2\gamma \varphi v - \omega v
    $$

    $$
    0 = \frac{1}{2}\nu \nabla^2 \varphi - q\varphi + \gamma |v|^2
    $$

    Para encontrarlas, se utiliza un **flujo de gradiente** en un tiempo artificial \(\tau\), que convierte el problema en un sistema parabólico disipativo:

    $$
    \frac{\partial v}{\partial \tau} = \frac{1}{2}\sigma \nabla^2 v + 2\gamma \varphi v
    $$

    $$
    \frac{\partial \varphi}{\partial \tau} = \frac{1}{2}\nu \nabla^2 \varphi - q\varphi + \gamma |v|^2
    $$
    """)

    st.header("Condiciones Iniciales")
    st.markdown(r"""
    Las condiciones iniciales son funciones gaussianas centradas en el origen, con amplitud y ancho configurables desde la barra lateral:

    $$
    v(x,y,0) = A_v \exp\left(-\frac{x^2 + y^2}{w_v}\right)
    $$

    $$
    \varphi(x,y,0) = A_\varphi \exp\left(-\frac{x^2 + y^2}{w_\varphi}\right)
    $$

    donde \(A_v\) y \(A_\varphi\) son las amplitudes (configurables como "Amplitud de v" y "Amplitud de φ"), y \(w_v\) y \(w_\varphi\) son los anchos (configurables como "Ancho de v" y "Ancho de φ"). Se imponen condiciones de contorno de Dirichlet homogéneas en \(\partial\Omega\).
    """)

    st.header("Método de Splitting (TSM)")
    st.markdown(r"""
    El sistema se descompone en tres subproblemas:

    1. **Subproblema Lineal \(A\) (Difusión):** Se resuelve de forma exacta en el espacio de Fourier usando la **Transformada Discreta de Seno (DST)**, que respeta las condiciones de Dirichlet homogéneas.

    2. **Subproblema No Lineal \(B_1\):** Tiene una constante de movimiento \(\epsilon = \varphi^2 - \frac{1}{2}|v|^2\), lo que permite una solución analítica exacta (tres casos según el signo de \(\epsilon\)).

    3. **Subproblema No Lineal \(B_2\):** Se resuelve con un factor de escala \(\rho = \left(1 - \frac{2\tau}{P}\mathcal{E}\right)^{-1/2}\), donde \(P\) es la norma y \(\mathcal{E}\) la energía.

    Para lograr **cuarto orden** en el tiempo, se utiliza el esquema de extrapolación de la Figura 1 del paper, que combina flujos de Lie-Trotter con pesos \(w_1 = -1/6\) y \(w_2 = 2/3\).
    """)

    st.info("Nota: El método es sensible a los parámetros. Si la raíz de B2 se vuelve negativa, reduzca el paso de tiempo dt.")

# ------------------------------------------
# Pestaña de Simulación
# ------------------------------------------
with tab_simulacion:
    if run_button:
        # --- Validaciones ---
        if dt <= 0 or t_total <= 0:
            st.error("El tiempo final y dt deben ser positivos.")
            st.stop()
        
        num_steps = int(t_total / dt)
        if num_steps > 100000:
            st.warning(f"El número de pasos es muy alto ({num_steps}). Considere aumentar dt o reducir t_total.")
        
        # --- Pre-cálculo ---
        L = N + 1
        dx = 2.0 * R / L
        x = np.linspace(-R + dx, R - dx, N)
        y = np.linspace(-R + dx, R - dx, N)
        X, Y = np.meshgrid(x, y, indexing='ij')
        
        theta = np.pi / (2.0 * R)
        k = np.arange(1, N + 1)
        lambda_k = (k * theta)**2
        Lambda_2D = lambda_k[:, None] + lambda_k[None, :]
        
        S = np.zeros((N, N))
        for i in range(N):
            for j in range(N):
                S[i, j] = np.sin(np.pi * (i + 1) * (j + 1) / L)
        
        norm_dst = (2.0 / L)**2
        
        def dst_2d(U): return S.T @ U @ S
        def idst_2d(U_hat): return norm_dst * (S @ U_hat @ S.T)
        
        # --- Funciones ---
        def paso_lineal(v, phi, dt_paso):
            if dt_paso == 0:
                return v, phi
            f_v = np.exp(-0.5 * sigma * dt_paso * Lambda_2D)
            f_phi = np.exp(-q * dt_paso) * np.exp(-0.5 * nu * dt_paso * Lambda_2D)
            v_hat = dst_2d(v)
            phi_hat = dst_2d(phi)
            return idst_2d(f_v * v_hat), idst_2d(f_phi * phi_hat)
        
        def calcular_energia_E(v, phi):
            v_hat = dst_2d(v)
            term_grad = 0.25 * sigma * np.sum(Lambda_2D * np.abs(v_hat)**2)
            term_pot = gamma * np.sum(phi * np.abs(v)**2)
            factor_norm = 4.0 * R**2 / L**2
            return np.real(factor_norm * (term_grad - term_pot))
        
        def paso_B1(v, phi, dt_paso):
            epsilon = phi**2 - 0.5 * np.abs(v)**2
            v_nuevo = np.zeros_like(v, dtype=complex)
            phi_nuevo = np.zeros_like(phi)
            
            # Caso 1: epsilon > 0
            mask_pos = epsilon > 0
            if np.any(mask_pos):
                kappa = np.sqrt(epsilon[mask_pos])
                p_tau = phi[mask_pos]
                v_tau = v[mask_pos]
                arg = 2 * kappa * dt_paso
                ch, sh = np.cosh(arg), np.sinh(arg)
                denom = kappa * ch - p_tau * sh
                phi_nuevo[mask_pos] = kappa * (p_tau * ch - kappa * sh) / denom
                v_nuevo[mask_pos] = (kappa * v_tau) / denom
            
            # Caso 2: epsilon < 0
            mask_neg = epsilon < 0
            if np.any(mask_neg):
                kappa = np.sqrt(-epsilon[mask_neg])
                p_tau = phi[mask_neg]
                v_tau = v[mask_neg]
                arg = 2 * kappa * dt_paso
                denom = kappa * np.cos(arg) - p_tau * np.sin(arg)
                phi_nuevo[mask_neg] = kappa * (p_tau * np.cos(arg) + kappa * np.sin(arg)) / denom
                v_nuevo[mask_neg] = (kappa * v_tau) / denom
            
            # Caso 3: epsilon == 0
            mask_zero = np.isclose(epsilon, 0.0, atol=1e-14)
            if np.any(mask_zero):
                p_tau = phi[mask_zero]
                v_tau = v[mask_zero]
                denom = 1.0 - 2.0 * dt_paso * p_tau
                phi_nuevo[mask_zero] = p_tau / denom
                v_nuevo[mask_zero] = v_tau / denom
            
            return v_nuevo, phi_nuevo
        
        def paso_B2(v, phi, dt_paso, P):
            E = calcular_energia_E(v, phi)
            raiz = 1.0 - (2.0 * dt_paso / P) * E
            if raiz <= 0:
                return None, None
            rho = 1.0 / np.sqrt(raiz)
            return rho * v, phi
        
        def flujo_lie_trotter(v, phi, h, orden='AB'):
            if orden == 'AB':
                v, phi = paso_lineal(v, phi, h)
                v, phi = paso_B1(v, phi, h)
                v, phi = paso_B2(v, phi, h, P)
                if v is None:
                    return None, None
            else:
                v, phi = paso_B1(v, phi, h)
                v, phi = paso_B2(v, phi, h, P)
                if v is None:
                    return None, None
                v, phi = paso_lineal(v, phi, h)
            return v, phi
        
        # --- Condiciones iniciales ---
        v = amp_v * np.exp(-((X)**2 + (Y)**2) / ancho_v)
        phi = amp_phi * np.exp(-((X)**2 + (Y)**2) / ancho_phi)
        
        v[0, :] = 0; v[-1, :] = 0; v[:, 0] = 0; v[:, -1] = 0
        phi[0, :] = 0; phi[-1, :] = 0; phi[:, 0] = 0; phi[:, -1] = 0
        
        v_ini = v.copy()
        phi_ini = phi.copy()
        
        P = 0.5 * np.sum(np.abs(v)**2) * dx**2
        if P <= 0:
            st.error("La constante P es cero o negativa. Ajuste la amplitud de v.")
            st.stop()
        
        # --- Métricas de conservación ---
        P0 = P
        P_hist = [0.0]  # delta_P/P0 en t=0
        intervalo_guardado = max(1, num_steps // 200)
        
        # --- Bucle TSM ---
        w1 = -1.0 / 6.0
        w2 = 2.0 / 3.0
        norma_v = []
        energia_E = []
        
        error_msg = None
        
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        for step in range(num_steps):
            # --- Worker 1, rama a ---
            v_1a, phi_1a = flujo_lie_trotter(v, phi, dt, orden='AB')
            if v_1a is None:
                error_msg = f"La raíz de B2 se volvió negativa en el Worker 1a, paso {step}. Reduzca dt."
                break
        
            # --- Worker 1, rama b ---
            v_1b, phi_1b = flujo_lie_trotter(v, phi, dt, orden='BA')
            if v_1b is None:
                error_msg = f"La raíz de B2 se volvió negativa en el Worker 1b, paso {step}. Reduzca dt."
                break
        
            # --- Worker 2 ---
            v_2, phi_2 = flujo_lie_trotter(v, phi, dt/2, orden='AB')
            if v_2 is None:
                error_msg = f"La raíz de B2 se volvió negativa en el Worker 2 (primer paso), paso {step}. Reduzca dt."
                break
            v_2, phi_2 = flujo_lie_trotter(v_2, phi_2, dt/2, orden='AB')
            if v_2 is None:
                error_msg = f"La raíz de B2 se volvió negativa en el Worker 2 (segundo paso), paso {step}. Reduzca dt."
                break
        
            # --- Worker 3 ---
            v_3, phi_3 = flujo_lie_trotter(v, phi, dt/2, orden='BA')
            if v_3 is None:
                error_msg = f"La raíz de B2 se volvió negativa en el Worker 3 (primer paso), paso {step}. Reduzca dt."
                break
            v_3, phi_3 = flujo_lie_trotter(v_3, phi_3, dt/2, orden='BA')
            if v_3 is None:
                error_msg = f"La raíz de B2 se volvió negativa en el Worker 3 (segundo paso), paso {step}. Reduzca dt."
                break
        
            # --- Combinación ---
            v = w1 * v_1a + w1 * v_1b + w2 * v_2 + w2 * v_3
            phi = w1 * phi_1a + w1 * phi_1b + w2 * phi_2 + w2 * phi_3
        
            if step % intervalo_guardado == 0:
                norma_v.append(np.linalg.norm(v) * dx)
                energia_E.append(calcular_energia_E(v, phi))
                P_actual = 0.5 * np.sum(np.abs(v)**2) * dx**2
                P_hist.append((P_actual - P0) / P0)
                progress_bar.progress(min(1.0, (step + 1) / num_steps))
                status_text.text(f"Paso {step+1}/{num_steps}")
        
            if np.isnan(v).any() or np.isnan(phi).any():
                error_msg = f"NaN detectado en el paso {step}. Reduzca dt."
                break
        
        progress_bar.empty()
        status_text.empty()
        
        # --- Resultados ---
        if error_msg:
            st.error(error_msg)
            st.warning("No se muestran gráficos porque la simulación no terminó correctamente.")
        else:
            st.success("Simulación completada con éxito.")
            
            # --- Gráficos ---
            fig, axes = plt.subplots(1, 3, figsize=(18, 5))
            
            c1 = axes[0].contourf(X, Y, np.abs(v_ini), cmap='viridis', levels=20)
            axes[0].set_title(r'$|v|$ inicial')
            fig.colorbar(c1, ax=axes[0])
            
            c2 = axes[1].contourf(X, Y, np.angle(v_ini), cmap='hsv', levels=20)
            axes[1].set_title(r'Fase de $v$ inicial')
            fig.colorbar(c2, ax=axes[1])
            
            c3 = axes[2].contourf(X, Y, phi_ini, cmap='plasma', levels=20)
            axes[2].set_title(r'$\varphi$ inicial')
            fig.colorbar(c3, ax=axes[2])
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
            
            fig, axes = plt.subplots(1, 3, figsize=(18, 5))
            
            c1 = axes[0].contourf(X, Y, np.abs(v), cmap='viridis', levels=20)
            axes[0].set_title(r'$|v|$ final')
            fig.colorbar(c1, ax=axes[0])
            
            c2 = axes[1].contourf(X, Y, np.angle(v), cmap='hsv', levels=20)
            axes[1].set_title(r'Fase de $v$ final')
            fig.colorbar(c2, ax=axes[1])
            
            c3 = axes[2].contourf(X, Y, phi, cmap='plasma', levels=20)
            axes[2].set_title(r'$\varphi$ final')
            fig.colorbar(c3, ax=axes[2])
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
            
            # --- Gráficos de evolución (los tres juntos) ---
            fig, axes = plt.subplots(1, 3, figsize=(18, 4))
            
            tiempos = np.arange(len(norma_v)) * intervalo_guardado * dt
            tiempos_P = np.arange(len(P_hist)) * intervalo_guardado * dt
            
            # Panel 1: Norma
            axes[0].plot(tiempos, norma_v, color='blue')
            axes[0].set_title('Evolución de la Norma')
            axes[0].set_xlabel('Tiempo')
            axes[0].set_ylabel('Norma L2')
            axes[0].grid(True)
            
            # Panel 2: Energía
            axes[1].plot(tiempos, energia_E, color='red')
            axes[1].set_title('Evolución de la Energía E')
            axes[1].set_xlabel('Tiempo')
            axes[1].set_ylabel('Energía')
            axes[1].grid(True)
            
            # Panel 3: Error relativo de P
            axes[2].plot(tiempos_P, P_hist, color='green')
            axes[2].set_title('Error relativo de P: ΔP / P0')
            axes[2].set_xlabel('Tiempo')
            axes[2].set_ylabel('ΔP / P0')
            axes[2].grid(True)
            
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
