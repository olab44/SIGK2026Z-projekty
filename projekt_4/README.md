# SIGK Projekt 4 – kompresja siatek 3D

## Dane

ModelNet10 small: 50 siatek (10 klas × 5). Trening: 4 pierwsze modele z klasy (40), test: ostatni (10);
do strojenia `train_core` (30) / `val` (10). Wejście sieci: siatka po `decimate_mesh` (QEM, 10%),
cel i metryki: oryginał znormalizowany do [-1,1]³. Przygotowanie: `python prepare_data.py`.

## Architektura

- **Model A** – autoenkoder: 2048 punktów z siatki zdecymowanej → enkoder (DGCNN lub PointNet) → kod `z`
  (tanh, kwantyzowany do 8 bitów) → dekoder deformujący ikosferę (MLP + bloki splotu grafowego).
  Wyjście ma stałą topologię (ikosfera L=2, 320 ścian).
- **Model B** – GNN na grafie siatki zdecymowanej, przesuwa wierzchołki (start = identyczność, przesunięcie
  ograniczone do ułamka długości krawędzi). Topologia bez zmian.
- Strata: Chamfer² + `1−|cos|` normalnych + regularyzacja długości krawędzi i laplasjanu (względem oryginału).

## Uruchomienie

```bash
pip install -r requirements.txt rtree pandas
python prepare_data.py
STEPS=20000 SEEDS="0 1 2" ./run_experiments.sh a_base e6_pointnet b_base          # trening (train_core -> val)
PHASE=final STEPS=20000 SEEDS="0 1 2" ./run_experiments.sh a_base b_base           # finał (train -> test)
python eval.py --split test --methods orig qem10 a:runs_final/a_base b:runs_final/b_base
python viz.py compare   # także: errors, curves <run>, bars, rd
```

## Kaggle (GPU)

```bash
git push   # kernel klonuje gałąź z GitHuba
uvx --with six kaggle kernels push -p jobs/2026-12-10_01_a-loss
uvx --with six kaggle kernels status olabuczma/sigk4-a-loss
```

## Eksperymenty

| Config | Co |
|---|---|
| `a_base` | Model A, DGCNN |
| `e6_pointnet` | Model A, PointNet (porównanie enkoderów) |
| `b_base` | Model B |
| `a_cd` | Model A, sama strata Chamfer (punkt wyjścia; `a_base` ma pełną stratę) |
| `a_overfit` | test diagnostyczny: overfit jednej siatki (`--only 0`) |

Tabela wynikowa (`results/table_main.md`): siatka | stopień kompresji | Chamfer | kątowe RMSE, dla QEM-10% i modeli,
plus wiersz `orig` (oryginał vs oryginał). Uwaga: kątowe RMSE z polecenia nie jest ~0 nawet dla oryginału
(nakładające się ściany o przeciwnej orientacji), stąd ten wiersz i pomocnicza kolumna `|cos|`.
