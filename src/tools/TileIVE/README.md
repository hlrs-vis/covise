# ive_tiler

Teilt Dreiecksgeometrie einer OpenSceneGraph-`.ive`-Datei in 1000 m × 1000 m große Kacheln und schreibt belegte Kacheln als einzelne `.ive`-Dateien. Für die Koordinaten werden alle Transformationen entlang des Szenengraph-Pfads berücksichtigt.

Jedes Dreieck wird vollständig anhand seines Schwerpunkts genau einer Kachel zugewiesen. Dreiecke an Kachelgrenzen werden weder zerschnitten noch dupliziert. Die Geometrie wird relativ zum Kachelursprung gespeichert und der Kachelursprung als Transformation abgelegt. Pro Kachel wird eine Geode je unterschiedlichem Material geschrieben; Geometrien mit gleichem Material werden dort zusammengefasst.

## Bauen

Voraussetzung ist eine installierte OpenSceneGraph-Entwicklungsumgebung sowie CMake:

```sh
cmake -S . -B build
cmake --build build --config Release
```

## Ausführen

```sh
ive_tiler eingabe.ive ausgabeordner
```

Die Dateien heißen `<Eingabename>_<x>_<y>.ive`. Die Kachelindizes entstehen aus `floor(x/1000)` und `floor(y/1000)` in den angewendeten Weltkoordinaten. Leere Kacheln und Geodes werden nicht geschrieben.
