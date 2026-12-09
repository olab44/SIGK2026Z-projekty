# SIGK Projekt 4 – kompresja siatek 3D

## Etap danych

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python prepare_data.py          
```

## Obserwacje o danych

- 50 plików `.off`, 10 klas × 5 (karta zbioru mówi „10 for each class", co jest nieprawdą). Same trójkąty.
- `simplify_quadric_decimation` wymaga pakietu `fast_simplification`.
- **Decymacja często nie osiąga 10%.** W 35 z 50 siatek `F_dec / F_clean > 0,11` (maks. 0,96);
  `F_clean` to liczba ścian po czyszczeniu, od której liczony jest cel. Mediana `F_dec / F_orig` ≈ 0,16,
  maks. 0,94. Przypuszczalnie QEM nie scala części krawędzi przy takiej topologii (niezweryfikowane).
  `F_dec / F_orig < 0,10` wynika z usunięcia ścian przy czyszczeniu.
- **QEM zmienia bbox.** Różnica między zdecymowaną a znormalizowanym oryginałem: mediana 0,003,
  ale w 10 siatkach > 0,05 (rozpiętość znormalizowanej siatki to 2). Maks. 0,59 (`night_stand_0254`);
  w teście `table_0490` 0,51 i `sofa_0778` 0,15. Samo czyszczenie bboxa nie zmienia.
  Ponieważ `decimate_mesh` normalizuje po uproszczeniu, siatki są wtedy przesunięte/przeskalowane
  względem siebie, co zawyży Chamfera baseline'u.
- **Jakość oryginałów:** watertight 2/50, spójna orientacja ścian 38/50, 38 siatek ma ściany zdegenerowane.
  W teście niespójną orientację mają `bathtub_0154`, `dresser_0278`, `night_stand_0276`
  (wpływa na kątowe RMSE). Po decymacji spójną orientację ma 29/50.
- **Budżet wyjścia sieci:** `F_dec` od 17 (train) i 52 (test) do 6282; mediana train ≈ 320, test ≈ 590.


## Dla części modelowej i metryk

- `MeshDataset(split, augment=...)` zwraca `points (N, 6)`, `transform (3, 3)`, `name`, `class_id`, `orig_path`.
- Przy augmentacji ten sam `transform` trzeba zastosować do celu (`data.dataset.apply_transform`).
  Odbicia domyślnie tylko w x i y; szum (`noise_std`) domyślnie wyłączony i dotyczy tylko wejścia.
- Powtarzalność: `common.seed.set_seed()`; w ewaluacji `sample_surface(..., seed=EVAL_SEED)`.
  `compute_normal_error` z polecenia nie przyjmuje ziarna, więc jego wynik będzie się lekko wahał.
- `compute_normal_error` używa `trimesh.proximity.closest_point`, które wymaga pakietu `rtree` (jeszcze nie ma go w `requirements.txt`).

## Etap modelowy

Zgodnie z poleceniem (SIGK Projekt 4): sieć zmniejszająca siatkę 3D, ocena względem
**znormalizowanego oryginału** metrykami: stopień kompresji (plik oryginału / plik wyjściowy),
Chamfer i kątowe RMSE (kod prowadzącego, bez zmian poza `import numpy`).
Wejściem sieci jest siatka po `decimate_mesh`; w tabeli porównujemy siatkę po `decimate_mesh` (QEM-10%)
z siatkami z sieci.

```
common/geometry.py  common/metrics.py  common/codec.py   # ikosfera, próbkowanie, metryki, strumień bitów
models/{encoders,decoder,model_a,model_b}.py              # A: enkoder->z->dekoder; B: GNN rafinujący
losses.py  train.py  eval.py  viz.py  run_experiments.sh  configs/ (a_base, b_base, e6_pointnet, a_overfit)
```

```bash
STEPS=20000 SEEDS="0 1 2" ./run_experiments.sh a_base b_base         # faza strojenia (train_core -> val)
PHASE=final STEPS=20000 ./run_experiments.sh a_base b_base           # faza finalna (train -> test, bez wyboru po teście)
.venv/bin/python eval.py --split test --methods orig qem10 qem_match320 a:runs_final/a_base b:runs_final/b_base
.venv/bin/python viz.py compare; .venv/bin/python viz.py errors; .venv/bin/python viz.py curves runs/a_base/0
```

### Ważne obserwacje (modele i metryki)

- **Kątowe RMSE z polecenia ma wysoką dolną granicę.** Oryginały ModelNet mają nakładające się ściany
  o przeciwnej orientacji, więc `closest_point` w ok. połowie próbek zwraca inną ścianę niż ta,
  z której próbkowano. Efekt: **oryginał vs oryginał daje 14–126°** (średnia po teście ≈ 81°), nie 0°.
  Dlatego `eval.py` dodaje wiersz `orig(floor)` oraz pomocniczą kolumnę `RMSE |cos|`
  (arccos|n·n'|, nieoficjalna, zero dla oryginału). Oficjalna kolumna jest zachowana.
- Z tego samego powodu strata normalnych używa `1 - |cos|` (`signed_normals: false`); wersja ze znakiem
  to osobna ablacja (opcja `signed_normals: true`).
- Asymetria `compute_normal_error` potwierdzona: (orig, dec) ≠ (dec, orig) (wypisywane przez `eval.py`).
- DGCNN (k=20, 2048 pkt) kosztuje ~2,5 s/krok na MPS przy batchu 8; w sesji uruchomiono wersję
  zmniejszoną (1024 pkt, k=10). Pełny budżet z planu (20 000 kroków × 3 seedy) wymaga GPU.
- Model A ma stałą topologię (ikosfera L=2: 320 ścian), a niektóre siatki testowe po decymacji mają mniej
  (`toilet_0393`: 52, `monitor_0557`: 116), więc dla nich A nie ma „mniej ścian" niż QEM-10%.
  Raportujemy to wprost (`level: 1` daje 80 ścian).
