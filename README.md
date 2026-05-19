# Pattern Formation App

Eine kleine Streamlit-App für den Kurstag: intuitiver Zufall vs. erzeugter Zufall auf einem 20×20-Raster.

## Installation

```bash
pip install -r requirements.txt
```

## Start

```bash
streamlit run app.py
```

## Nutzung im Kurs

1. App auf dem Dozierenden-Laptop starten.
2. Studierenden die angezeigte Netzwerk-URL per QR-Code geben, z. B. `http://192.168.x.x:8501`.
3. Studierende öffnen **Punkte setzen**.
4. Beamer zeigt **Live-Dashboard**.
5. Phase 1: 20 Punkte intuitiv zufällig setzen.
6. Phase 2: 20 Punkte über Zufallszahlen oder Zufallsbutton setzen.
7. CSV exportieren.

## Metriken

- Direkte Nachbarschaftspaare
- Mittlerer nächster Nachbarabstand
- Standardabweichung nächster Nachbarabstand
- Clusterzahl
- Größter Cluster
- Leere 2×2-Blöcke
