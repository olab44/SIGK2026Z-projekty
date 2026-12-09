# SIGK Projekt 4 – kompresja siatek 3D

## Etap danych

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python prepare_data.py          # pobranie → podział → decymacja → normalizacja → kontrole → statystyki → testy
```

Wszystko uruchamiamy z katalogu `projekt_4/`. Pojedynczy krok: `python -m data.<nazwa>`.

| Plik | Zawartość |
|---|---|
| `data/raw_inventory.txt` | inspekcja pobranego zbioru |
| `data/split.json` | train 40 (= train_core 30 + val 10), test 10 |
| `data/stats.csv` | liczby wierzchołków/ścian i rozmiary (E0) |
| `data/quality.csv` | flagi jakości, po wierszu na oryginał i wersję zdecymowaną |
| `data/bbox_check.csv` | różnice bbox: zdecymowana minus znormalizowany oryginał |
| `reports/figures/` | `faces_hist.png`, `face_ratio.png` |

Siatki (`data/raw`, `data/decimated`, `data/original_norm`) nie są w repo.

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

## Decyzje (punkty 2–4 do potwierdzenia z prowadzącym)

1. **Liczba plików:** 50, zgodnie z poleceniem.
2. **Oryginał do metryk:** bez czyszczenia z `decimate_mesh`, tylko normalizacja. `trimesh.load` przy
   wczytaniu i tak scala zduplikowane wierzchołki (liczba ścian bez zmian).
3. **Stopień kompresji:** zapisujemy wszystkie warianty. `ratio_file_dec` porównuje pliki zapisane tym samym
   eksporterem (mediana w teście 6,8); `ratio_file_dec_vs_raw` odnosi się do pobranego pliku (7,6);
   `raw_orig`/`raw_dec` to rozmiar niezależny od formatu.
4. **Format siatek:** `.off`.

## Dla części modelowej i metryk

- `MeshDataset(split, augment=...)` zwraca `points (N, 6)`, `transform (3, 3)`, `name`, `class_id`, `orig_path`.
- Przy augmentacji ten sam `transform` trzeba zastosować do celu (`data.dataset.apply_transform`).
  Odbicia domyślnie tylko w x i y; szum (`noise_std`) domyślnie wyłączony i dotyczy tylko wejścia.
- Powtarzalność: `common.seed.set_seed()`; w ewaluacji `sample_surface(..., seed=EVAL_SEED)`.
  `compute_normal_error` z polecenia nie przyjmuje ziarna, więc jego wynik będzie się lekko wahał.
- `compute_normal_error` używa `trimesh.proximity.closest_point`, które wymaga pakietu `rtree` (jeszcze nie ma go w `requirements.txt`).
