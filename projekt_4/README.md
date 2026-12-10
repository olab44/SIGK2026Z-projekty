# SIGK Projekt 4 – kompresja siatek 3D

## Dane

ModelNet10 small: 50 siatek (10 klas × 5). Trening: 4 pierwsze modele z klasy (40), test: ostatni (10);
do strojenia `train_core` (30) / `val` (10). Wejście sieci: siatka po `decimate_mesh` (QEM, 10%),
cel i metryki: oryginał znormalizowany do [-1,1]³. Przygotowanie: `python prepare_data.py`.

## Architektura

**NPM (Neural Progressive Meshes, `npm/`, plan w `plan_npm.md`)** – główna metoda. Zapisujemy grubą siatkę `M⁰`
(`decimate_mesh`, `ratio=0.025`) plus rzadkie, skwantyzowane cechy (8 liczb na ścianę). Dekoder dzieli każdy trójkąt na 4
i sieć (splot po siatce w stylu SubdivNet) przesuwa nowe wierzchołki ku oryginałowi; koder (tylko po stronie nadawcy,
widzi oryginał) wylicza cechy. Strata: `L_corr + L_jac + 0.1·L_sparsity` (+ opcjonalnie Chamfer/normalne).
Stopień kompresji = plik oryginału / (plik `M⁰` + strumień cech). Wyjście ma 4× więcej ścian niż `M⁰`.

Wcześniejsze podejścia (`models/`, `train.py`): Model A (autoenkoder → deformowana ikosfera) i Model B (GNN
rafinujący siatkę QEM). Oba nie pobiły QEM-10% na walidacji; zostają jako wyniki negatywne.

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

NPM: `python -m npm.train --config configs/npm_base.yaml --out runs/npm_base/0`, ewaluacja
`python -m npm.eval --split val --runs npm_base=runs/npm_base`. Kaggle: `jobs/2026-12-10_03_npm`.

## Eksperymenty

| Config | Co |
|---|---|
| `a_base` | Model A, DGCNN |
| `e6_pointnet` | Model A, PointNet (porównanie enkoderów) |
| `b_base` | Model B |
| `a_cd` | Model A, sama strata Chamfer (punkt wyjścia; `a_base` ma pełną stratę) |
| `npm_base` | NPM, strata z pracy (corr + jakobian + rzadkość) |
| `npm_aux` | NPM + dodatkowe straty Chamfer i normalnych |
| `a_overfit` | test diagnostyczny: overfit jednej siatki (`--only 0`) |

Tabela wynikowa (`results/table_main.md`): siatka | stopień kompresji | Chamfer | kątowe RMSE, dla QEM-10% i modeli,
plus wiersz `orig` (oryginał vs oryginał). Uwaga: kątowe RMSE z polecenia nie jest ~0 nawet dla oryginału
(nakładające się ściany o przeciwnej orientacji), stąd ten wiersz i pomocnicza kolumna `|cos|`.
