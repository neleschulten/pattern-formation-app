import json
import math
import sqlite3
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

# ============================================================
# Pattern Formation App
# Modul 1: Intuitiver Zufall vs. echter Zufall
# ------------------------------------------------------------
# Starten mit:
#   streamlit run app.py
# ============================================================

GRID_SIZE = 20
MAX_POINTS = 20
DB_PATH = Path(__file__).parent / "pattern_data.sqlite"

PHASES = {
    "Phase 1: intuitiver Zufall": "intuitiv",
    "Phase 2: erzeugter Zufall": "zufall",
}


def init_db() -> None:
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS submissions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            participant TEXT NOT NULL,
            phase_label TEXT NOT NULL,
            phase_key TEXT NOT NULL,
            points_json TEXT NOT NULL,
            n_points INTEGER NOT NULL,
            direct_neighbour_pairs INTEGER NOT NULL,
            mean_nearest_distance REAL,
            sd_nearest_distance REAL,
            cluster_count INTEGER NOT NULL,
            largest_cluster INTEGER NOT NULL,
            empty_2x2_blocks INTEGER NOT NULL
        )
        """
    )
    conn.commit()
    conn.close()


def load_data() -> pd.DataFrame:
    conn = sqlite3.connect(DB_PATH)
    try:
        df = pd.read_sql_query("SELECT * FROM submissions ORDER BY timestamp DESC", conn)
    except Exception:
        df = pd.DataFrame()
    conn.close()
    return df


def save_submission(participant: str, phase_label: str, phase_key: str, points: list[tuple[int, int]]) -> None:
    metrics = calculate_metrics(points)
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO submissions (
            timestamp, participant, phase_label, phase_key, points_json, n_points,
            direct_neighbour_pairs, mean_nearest_distance, sd_nearest_distance,
            cluster_count, largest_cluster, empty_2x2_blocks
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            datetime.now().isoformat(timespec="seconds"),
            participant.strip(),
            phase_label,
            phase_key,
            json.dumps(points),
            len(points),
            metrics["direct_neighbour_pairs"],
            metrics["mean_nearest_distance"],
            metrics["sd_nearest_distance"],
            metrics["cluster_count"],
            metrics["largest_cluster"],
            metrics["empty_2x2_blocks"],
        ),
    )
    conn.commit()
    conn.close()


def delete_all_data() -> None:
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("DELETE FROM submissions")
    conn.commit()
    conn.close()


def parse_points(points_json: str) -> list[tuple[int, int]]:
    try:
        return [tuple(p) for p in json.loads(points_json)]
    except Exception:
        return []


def grid_from_points(points: list[tuple[int, int]]) -> np.ndarray:
    grid = np.zeros((GRID_SIZE, GRID_SIZE), dtype=int)
    for r, c in points:
        if 0 <= r < GRID_SIZE and 0 <= c < GRID_SIZE:
            grid[r, c] = 1
    return grid


def calculate_metrics(points: list[tuple[int, int]]) -> dict:
    point_set = set(points)
    n = len(points)

    # Direkte Nachbarschaften: orthogonal + diagonal, aber jedes Paar nur einmal.
    neighbour_offsets = [
        (-1, -1), (-1, 0), (-1, 1),
        (0, -1),           (0, 1),
        (1, -1),  (1, 0),  (1, 1),
    ]
    counted_pairs = set()
    for r, c in point_set:
        for dr, dc in neighbour_offsets:
            nb = (r + dr, c + dc)
            if nb in point_set:
                pair = tuple(sorted([(r, c), nb]))
                counted_pairs.add(pair)
    direct_neighbour_pairs = len(counted_pairs)

    # Nächster-Nachbar-Abstand nach euklidischer Distanz in Rastereinheiten.
    nearest_distances = []
    if n >= 2:
        for i, (r1, c1) in enumerate(points):
            distances = []
            for j, (r2, c2) in enumerate(points):
                if i == j:
                    continue
                distances.append(math.sqrt((r1 - r2) ** 2 + (c1 - c2) ** 2))
            nearest_distances.append(min(distances))
        mean_nearest_distance = float(np.mean(nearest_distances))
        sd_nearest_distance = float(np.std(nearest_distances, ddof=0))
    else:
        mean_nearest_distance = None
        sd_nearest_distance = None

    # Cluster: zusammenhängende Komponenten mit 8er-Nachbarschaft.
    visited = set()
    cluster_sizes = []
    for p in point_set:
        if p in visited:
            continue
        stack = [p]
        visited.add(p)
        size = 0
        while stack:
            current = stack.pop()
            size += 1
            r, c = current
            for dr, dc in neighbour_offsets:
                nb = (r + dr, c + dc)
                if nb in point_set and nb not in visited:
                    visited.add(nb)
                    stack.append(nb)
        cluster_sizes.append(size)

    cluster_count = sum(1 for s in cluster_sizes if s >= 2)
    largest_cluster = max(cluster_sizes) if cluster_sizes else 0

    # Leere 2x2-Blöcke: lokale Leerstellen im Raster.
    grid = grid_from_points(points)
    empty_2x2_blocks = 0
    for r in range(GRID_SIZE - 1):
        for c in range(GRID_SIZE - 1):
            if grid[r:r+2, c:c+2].sum() == 0:
                empty_2x2_blocks += 1

    return {
        "direct_neighbour_pairs": direct_neighbour_pairs,
        "mean_nearest_distance": mean_nearest_distance,
        "sd_nearest_distance": sd_nearest_distance,
        "cluster_count": cluster_count,
        "largest_cluster": largest_cluster,
        "empty_2x2_blocks": empty_2x2_blocks,
    }


def generate_random_points() -> list[tuple[int, int]]:
    all_cells = [(r, c) for r in range(GRID_SIZE) for c in range(GRID_SIZE)]
    selected = np.random.choice(len(all_cells), size=MAX_POINTS, replace=False)
    return [all_cells[i] for i in selected]


def cell_key(r: int, c: int) -> str:
    return f"cell_{r}_{c}"


def reset_grid_state() -> None:
    for r in range(GRID_SIZE):
        for c in range(GRID_SIZE):
            st.session_state[cell_key(r, c)] = False


def set_points_in_state(points: list[tuple[int, int]]) -> None:
    reset_grid_state()
    for r, c in points:
        st.session_state[cell_key(r, c)] = True


def get_points_from_state() -> list[tuple[int, int]]:
    points = []
    for r in range(GRID_SIZE):
        for c in range(GRID_SIZE):
            if st.session_state.get(cell_key(r, c), False):
                points.append((r, c))
    return points


def render_click_grid() -> list[tuple[int, int]]:
    # Hinweis: Streamlit-checkboxen sind nicht perfekt als Pixelgrid, aber sehr stabil und mobil nutzbar.
    points_before = get_points_from_state()
    n_before = len(points_before)

    st.caption(f"Gesetzte Punkte: {n_before}/{MAX_POINTS}")
    st.markdown(
        """
        <style>
        div[data-testid="stHorizontalBlock"] { gap: 0.12rem; }
        label[data-testid="stWidgetLabel"] { display: none; }
        div[data-testid="stCheckbox"] { min-height: 1.15rem; }
        div[data-testid="stCheckbox"] label { min-height: 1.15rem; }
        div[data-testid="stCheckbox"] p { font-size: 0px; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    for r in range(GRID_SIZE):
        cols = st.columns(GRID_SIZE)
        for c in range(GRID_SIZE):
            key = cell_key(r, c)
            with cols[c]:
                st.checkbox("", key=key)

    points = get_points_from_state()
    if len(points) > MAX_POINTS:
        # Entfernt zuletzt nach Rasterreihenfolge hinzugekommenen Überschuss nicht perfekt,
        # verhindert aber zuverlässig mehr als 20 aktive Punkte.
        extra = len(points) - MAX_POINTS
        for r, c in reversed(points):
            if extra <= 0:
                break
            st.session_state[cell_key(r, c)] = False
            extra -= 1
        st.warning(f"Maximal {MAX_POINTS} Punkte erlaubt. Überschüssige Punkte wurden entfernt.")
        st.rerun()
    return get_points_from_state()


def render_static_grid(points: list[tuple[int, int]], small: bool = True) -> None:
    grid = grid_from_points(points)
    cell_size = "12px" if small else "18px"
    html = [f'<div style="display:grid;grid-template-columns:repeat({GRID_SIZE},{cell_size});gap:1px;">']
    for r in range(GRID_SIZE):
        for c in range(GRID_SIZE):
            bg = "#111" if grid[r, c] else "#f4f4f4"
            border = "#ddd" if not grid[r, c] else "#111"
            html.append(
                f'<div style="width:{cell_size};height:{cell_size};background:{bg};border:1px solid {border};"></div>'
            )
    html.append("</div>")
    st.markdown("".join(html), unsafe_allow_html=True)


def student_view() -> None:
    st.header("Punkte setzen")
    st.write("Setze genau 20 Punkte auf das 20×20-Raster. Tippe ein Feld erneut an, um einen Punkt zu entfernen.")

    participant = st.text_input("Name oder Gruppencode", placeholder="z. B. Gruppe A oder Anna")
    phase_label = st.selectbox("Phase", list(PHASES.keys()))
    phase_key = PHASES[phase_label]

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        if st.button("Raster leeren"):
            reset_grid_state()
            st.rerun()
    with col_b:
        if st.button("20 zufällige Punkte erzeugen"):
            set_points_in_state(generate_random_points())
            st.rerun()
    with col_c:
        st.caption("Für Phase 2 optional nutzbar.")

    points = render_click_grid()

    metrics = calculate_metrics(points)
    with st.expander("Meine aktuellen Kennwerte anzeigen", expanded=False):
        st.write(
            {
                "Punkte": len(points),
                "direkte Nachbarschaftspaare": metrics["direct_neighbour_pairs"],
                "mittlerer nächster Nachbarabstand": None if metrics["mean_nearest_distance"] is None else round(metrics["mean_nearest_distance"], 2),
                "Clusterzahl": metrics["cluster_count"],
                "größter Cluster": metrics["largest_cluster"],
                "leere 2×2-Blöcke": metrics["empty_2x2_blocks"],
            }
        )

    if st.button("Abgeben", type="primary"):
        if not participant.strip():
            st.error("Bitte gib einen Namen oder Gruppencode ein.")
        elif len(points) != MAX_POINTS:
            st.error(f"Bitte genau {MAX_POINTS} Punkte setzen. Aktuell: {len(points)}")
        else:
            save_submission(participant, phase_label, phase_key, points)
            st.success("Abgabe gespeichert. Du kannst jetzt zur nächsten Phase wechseln oder das Raster leeren.")


def dashboard_view() -> None:
    st.header("Live-Dashboard")
    df = load_data()

    c1, c2 = st.columns([1, 1])
    with c1:
        auto_refresh = st.checkbox("Dashboard automatisch aktualisieren", value=True)
    with c2:
        if st.button("Jetzt aktualisieren"):
            st.rerun()

    if auto_refresh:
        try:
            from streamlit_autorefresh import st_autorefresh
            st_autorefresh(interval=3000, key="dashboard_refresh")
        except Exception:
            st.caption("Automatische Aktualisierung optional: pip install streamlit-autorefresh")

    if df.empty:
        st.info("Noch keine Abgaben vorhanden.")
        return

    st.subheader("Mittelwerte nach Phase")
    summary = (
        df.groupby("phase_label", as_index=False)
        .agg(
            Abgaben=("id", "count"),
            Nachbarschaften_MW=("direct_neighbour_pairs", "mean"),
            Abstand_MW=("mean_nearest_distance", "mean"),
            Cluster_MW=("cluster_count", "mean"),
            Groesster_Cluster_MW=("largest_cluster", "mean"),
            Leere_2x2_Bloecke_MW=("empty_2x2_blocks", "mean"),
        )
    )
    st.dataframe(summary.round(2), use_container_width=True, hide_index=True)

    st.subheader("Einzelwerte")
    display_cols = [
        "timestamp", "participant", "phase_label", "n_points",
        "direct_neighbour_pairs", "mean_nearest_distance", "sd_nearest_distance",
        "cluster_count", "largest_cluster", "empty_2x2_blocks",
    ]
    pretty = df[display_cols].rename(columns={
        "timestamp": "Zeit",
        "participant": "Name/Gruppe",
        "phase_label": "Phase",
        "n_points": "Punkte",
        "direct_neighbour_pairs": "direkte Nachbarschaften",
        "mean_nearest_distance": "mittl. nächster Abstand",
        "sd_nearest_distance": "SD nächster Abstand",
        "cluster_count": "Clusterzahl",
        "largest_cluster": "größter Cluster",
        "empty_2x2_blocks": "leere 2×2-Blöcke",
    })
    st.dataframe(pretty.round(2), use_container_width=True, hide_index=True)

    st.subheader("Muster-Galerie")
    latest_first = df.sort_values("timestamp", ascending=False)
    cols = st.columns(3)
    for idx, (_, row) in enumerate(latest_first.iterrows()):
        with cols[idx % 3]:
            st.markdown(f"**{row['participant']}**")
            st.caption(row["phase_label"])
            render_static_grid(parse_points(row["points_json"]), small=True)
            st.caption(
                f"Nachb.: {row['direct_neighbour_pairs']} | "
                f"Abstand: {row['mean_nearest_distance']:.2f} | "
                f"Cluster: {row['cluster_count']}"
            )

    csv = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "CSV exportieren",
        data=csv,
        file_name="pattern_formation_data.csv",
        mime="text/csv",
    )

    with st.expander("Admin: Daten löschen"):
        st.warning("Das löscht alle gespeicherten Abgaben dieser App-Instanz.")
        confirm = st.text_input("Zum Löschen bitte LOESCHEN eingeben")
        if st.button("Alle Daten löschen") and confirm == "LOESCHEN":
            delete_all_data()
            st.success("Daten gelöscht.")
            st.rerun()


def instructions_view() -> None:
    st.header("Kurzanleitung")
    st.markdown(
        """
        ### Ziel
        Die App vergleicht zwei Arten von Punktmustern:
        
        1. **intuitiver Zufall**: Menschen setzen Punkte so, wie sie glauben, dass Zufall aussieht.
        2. **erzeugter Zufall**: Punkte werden über Zufallszahlen oder den Zufallsbutton gesetzt.
        
        ### Durchführung im Kurs
        - QR-Code zur App teilen.
        - Studierende öffnen die Ansicht **Punkte setzen**.
        - Jede Person/Gruppe setzt in Phase 1 genau 20 Punkte.
        - Dashboard am Beamer öffnen.
        - Danach Phase 2 durchführen und vergleichen.
        
        ### Metriken
        - **Direkte Nachbarschaften**: Wie oft liegen Punkte direkt nebeneinander?
        - **Mittlerer nächster Nachbarabstand**: Wie weit ist ein Punkt im Schnitt vom nächsten Punkt entfernt?
        - **Clusterzahl**: Wie viele zusammenhängende Punktgruppen gibt es?
        - **Leere 2×2-Blöcke**: Wie viele kleine Leerflächen entstehen?
        
        ### Didaktische Leitfrage
        Warum erzeugt echter Zufall Cluster und Lücken, während Menschen Zufall oft zu gleichmäßig darstellen?
        """
    )


def main() -> None:
    st.set_page_config(page_title="Pattern Formation App", layout="wide")
    init_db()
    st.title("Pattern Formation App")
    st.caption("Modul 1: intuitiver Zufall vs. echter Zufall")

    view = st.sidebar.radio(
        "Ansicht",
        ["Punkte setzen", "Live-Dashboard", "Kurzanleitung"],
    )

    if view == "Punkte setzen":
        student_view()
    elif view == "Live-Dashboard":
        dashboard_view()
    else:
        instructions_view()


if __name__ == "__main__":
    main()
