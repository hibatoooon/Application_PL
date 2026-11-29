
import streamlit as st
import pulp
import numpy as np
import matplotlib.pyplot as plt
from itertools import combinations

# Configuration
st.set_page_config(
    page_title="Résolution graphique des PL",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Résolution graphique d'un problème linéaire")
st.write("Application de résolution des problèmes linéaires par approche graphique.")

# ------------------------------------------------
# 1. FONCTION OBJECTIF
# ------------------------------------------------

st.header("1. Fonction objectif")

sens = st.selectbox(
    "Type d'optimisation",
    ["Maximisation", "Minimisation"]
)

col1, col2 = st.columns(2)

with col1:
    c1 = st.number_input("Coefficient de x1", value=5.0)

with col2:
    c2 = st.number_input("Coefficient de x2", value=4.0)

st.latex(f"Z = {c1}x_1 + {c2}x_2")

# ------------------------------------------------
# 2. CONTRAINTES
# ------------------------------------------------

st.header("2. Contraintes")

valeurs_initiales = [
    (8.0, -3.0, "<=", 48.0),
    (1.0, 0.0, "<=", 9.0),
    (2.0, 4.0, "<=", 36.0),
    (2.0, 5.0, ">=", 10.0),
    (-1.0, 1.0, "<=", 5.0)
]

if "nombre" not in st.session_state:
    st.session_state.nombre = 5

col_a, col_b = st.columns(2)

with col_a:
    if st.button("➕ Ajouter une contrainte"):
        if st.session_state.nombre < 10:
            st.session_state.nombre += 1
        else:
            st.warning("Maximum : 10 contraintes.")

with col_b:
    if st.button("➖ Supprimer une contrainte"):
        if st.session_state.nombre > 1:
            st.session_state.nombre -= 1

contraintes = []

for i in range(st.session_state.nombre):

    st.subheader(f"Contrainte {i+1}")

    if i < len(valeurs_initiales):
        a0, b0, s0, d0 = valeurs_initiales[i]
    else:
        a0, b0, s0, d0 = 1.0, 1.0, "<=", 10.0

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        a = st.number_input(
            "Coefficient x1",
            value=a0,
            key=f"a_{i}"
        )

    with col2:
        b = st.number_input(
            "Coefficient x2",
            value=b0,
            key=f"b_{i}"
        )

    with col3:
        signe = st.selectbox(
            "Signe",
            ["<=", ">=", "="],
            index=["<=", ">=", "="].index(s0),
            key=f"signe_{i}"
        )

    with col4:
        d = st.number_input(
            "Second membre",
            value=d0,
            key=f"d_{i}"
        )

    contraintes.append((a, b, signe, d))

# ------------------------------------------------
# 3. FONCTION DE VERIFICATION
# ------------------------------------------------

def est_realisable(x, y, contraintes):

    if x < -1e-7 or y < -1e-7:
        return False

    for a, b, signe, d in contraintes:

        valeur = a*x + b*y

        if signe == "<=" and valeur > d + 1e-7:
            return False

        if signe == ">=" and valeur < d - 1e-7:
            return False

        if signe == "=" and abs(valeur-d) > 1e-7:
            return False

    return True


# ------------------------------------------------
# 4. CALCUL DES SOMMETS
# ------------------------------------------------

def calculer_sommets(contraintes):

    lignes = [(1, 0, 0), (0, 1, 0)]

    for a, b, signe, d in contraintes:

        lignes.append((a, b, d))

    sommets = []

    for l1, l2 in combinations(lignes, 2):

        A = np.array([
            [l1[0], l1[1]],
            [l2[0], l2[1]]
        ])

        B = np.array([l1[2], l2[2]])

        if abs(np.linalg.det(A)) < 1e-9:
            continue

        point = np.linalg.solve(A, B)

        x, y = point

        if est_realisable(x, y, contraintes):

            if not any(np.allclose(point, p) for p in sommets):
                sommets.append(point)

    return sommets


# ------------------------------------------------
# 5. CONSTRUCTION DE LA REGION REALISABLE
# ------------------------------------------------

def decouper_polygone(poly, a, b, c):

    resultat = []

    if len(poly) == 0:
        return resultat

    for i in range(len(poly)):

        P = np.array(poly[i])
        Q = np.array(poly[(i+1) % len(poly)])

        vp = a*P[0] + b*P[1] - c
        vq = a*Q[0] + b*Q[1] - c

        dedans_p = vp <= 1e-8
        dedans_q = vq <= 1e-8

        if dedans_p and dedans_q:
            resultat.append(Q)

        elif dedans_p and not dedans_q:
            t = vp / (vp-vq)
            resultat.append(P + t*(Q-P))

        elif not dedans_p and dedans_q:
            t = vp / (vp-vq)
            resultat.append(P + t*(Q-P))
            resultat.append(Q)

    return resultat


# ------------------------------------------------
# 6. RESOLUTION DU PROBLEME
# ------------------------------------------------

if st.button("🚀 Résoudre le problème", type="primary"):

    if c1 == 0 and c2 == 0:
        st.error("La fonction objectif doit avoir au moins un coefficient non nul.")

    elif all(a == 0 and b == 0 for a, b, _, _ in contraintes):
        st.error("Les contraintes ne doivent pas toutes avoir des coefficients nuls.")

    else:

        probleme = pulp.LpProblem(
            "Probleme_lineaire",
            pulp.LpMaximize if sens == "Maximisation"
            else pulp.LpMinimize
        )

        x1 = pulp.LpVariable("x1", lowBound=0)
        x2 = pulp.LpVariable("x2", lowBound=0)

        probleme += c1*x1 + c2*x2

        for i, (a, b, signe, d) in enumerate(contraintes):

            expression = a*x1 + b*x2

            if signe == "<=":
                probleme += expression <= d, f"C{i+1}"

            elif signe == ">=":
                probleme += expression >= d, f"C{i+1}"

            else:
                probleme += expression == d, f"C{i+1}"

        try:
            probleme.solve()
        except Exception as e:
            st.error("Impossible de lancer le solveur PuLP.")
            st.code(str(e))
            st.info('Si CBC est absent, essaie : python -m pip install "pulp[cbc]"')
            st.stop()

        statut = pulp.LpStatus[probleme.status]

        st.header("3. Résultats de la résolution")

        st.write("Statut :", statut)

        if statut == "Optimal":

            X = pulp.value(x1)
            Y = pulp.value(x2)
            Z = pulp.value(probleme.objective)

            col1, col2, col3 = st.columns(3)

            col1.metric("x1 optimal", f"{X:.3f}")
            col2.metric("x2 optimal", f"{Y:.3f}")
            col3.metric("Z optimal", f"{Z:.3f}")

            st.success("Une solution optimale a été trouvée.")

        elif statut == "Infeasible":
            st.error("Le problème ne possède aucune solution réalisable.")

        elif statut == "Unbounded":
            st.warning("Le problème est non borné : il n'existe pas de valeur optimale finie.")

        else:
            st.warning(f"Le solveur a terminé avec le statut : {statut}")

        # ------------------------------------------------
        # 7. GRAPHIQUE
        # ------------------------------------------------

        st.header("4. Représentation graphique")

        sommets = calculer_sommets(contraintes)

        xmax = max([p[0] for p in sommets] + [10]) * 1.25 + 1
        ymax = max([p[1] for p in sommets] + [10]) * 1.25 + 1

        fig, ax = plt.subplots(figsize=(10, 7))

        xx = np.linspace(0, xmax, 500)

        for i, (a, b, signe, d) in enumerate(contraintes):

            if abs(b) > 1e-9:
                yy = (d-a*xx)/b
                ax.plot(xx, yy, label=f"C{i+1}: {a}x1 + {b}x2 = {d}")

            elif abs(a) > 1e-9:
                ax.axvline(d/a, label=f"C{i+1}")

        # Région réalisable
        poly = [
            [0, 0],
            [xmax, 0],
            [xmax, ymax],
            [0, ymax]
        ]

        for a, b, signe, d in contraintes:

            if signe == "<=":
                poly = decouper_polygone(poly, a, b, d)

            elif signe == ">=":
                poly = decouper_polygone(poly, -a, -b, -d)

            else:
                poly = decouper_polygone(poly, a, b, d)
                poly = decouper_polygone(poly, -a, -b, -d)

        if len(poly) >= 3:
            poly = np.array(poly)
            ax.fill(
                poly[:, 0],
                poly[:, 1],
                color="green",
                alpha=0.25,
                label="Région réalisable"
            )

        elif len(poly) > 0:
            poly = np.array(poly)
            ax.scatter(poly[:, 0], poly[:, 1],
                       color="green", label="Région réalisable")

        # Sommets
        if sommets:

            sx = [p[0] for p in sommets]
            sy = [p[1] for p in sommets]

            ax.scatter(
                sx, sy,
                color="blue",
                label="Sommets réalisables",
                zorder=4
            )

            for x, y in sommets:
                ax.annotate(
                    f"({x:.2f}, {y:.2f})",
                    (x, y),
                    xytext=(5, 5),
                    textcoords="offset points"
                )

        # Solution optimale
        if statut == "Optimal":

            ax.scatter(
                X, Y,
                color="red",
                marker="*",
                s=250,
                label="Solution optimale",
                zorder=5
            )

            # Droite de la fonction objectif
            if abs(c2) > 1e-9:
                yy = (Z-c1*xx)/c2
                ax.plot(
                    xx, yy,
                    "--",
                    color="red",
                    label="Fonction objectif"
                )

            elif abs(c1) > 1e-9:
                ax.axvline(Z/c1, linestyle="--",
                           color="red", label="Fonction objectif")

        ax.set_xlim(0, xmax)
        ax.set_ylim(0, ymax)
        ax.set_xlabel("x1")
        ax.set_ylabel("x2")
        ax.set_title("Représentation graphique du problème")
        ax.grid(True)
        ax.legend()

        st.pyplot(fig)

        # ------------------------------------------------
        # 8. TABLEAU DES SOMMETS
        # ------------------------------------------------

        st.header("5. Tableau des sommets")

        if sommets:

            for i, (x, y) in enumerate(sommets):

                valeur = c1*x + c2*y

                st.write(
                    f"Sommet {i+1} : "
                    f"x1 = {x:.3f}, "
                    f"x2 = {y:.3f}, "
                    f"Z = {valeur:.3f}"
                )

        else:
            st.write("Aucun sommet réalisable trouvé.")
