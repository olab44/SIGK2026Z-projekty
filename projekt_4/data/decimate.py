"""Krok 5: decymacja kodem prowadzącego -> data/decimated/.

Funkcja decimate_mesh jest przepisana z treści polecenia BEZ ZMIAN.
"""
import trimesh


def decimate_mesh(input_path, output_path, ratio=0.10, normalize=True):
    mesh = trimesh.load(input_path, force='mesh')

    # 1. Clean mesh
    mesh.merge_vertices()
    mesh.update_faces(mesh.unique_faces())
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.remove_unreferenced_vertices()

    # 2. Compute target face count
    current_faces = len(mesh.faces)
    target_faces = int(current_faces * ratio)

    if target_faces < 4:
        raise ValueError(f"Mesh is too small to decimate further "
                         f"(currently {current_faces} faces).")

    # 3. Quadric Error Metrics (QEM) decimation
    mesh_simplified = (
        mesh.simplify_quadric_decimation(face_count=target_faces))

    # 4. Optional normalization to [-1, 1]^3 bounding box
    if normalize:
        mesh_simplified.vertices -= mesh_simplified.bounding_box.centroid
        max_extent = mesh_simplified.extents.max()
        if max_extent > 0:
            mesh_simplified.vertices /= (max_extent / 2.0)

    mesh_simplified.export(output_path)
    return mesh_simplified


# --- koniec kodu prowadzącego ---


def main() -> None:
    from common.io import load_mesh
    from common.paths import DECIMATED, RAW, mesh_path
    from data.split import all_meshes

    failed = []
    for rel in all_meshes():
        out = mesh_path(DECIMATED, rel)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.unlink(missing_ok=True)  # nie zostawiać wyniku z poprzedniego uruchomienia
        before = load_mesh(RAW / rel)
        try:
            decimate_mesh(RAW / rel, out, ratio=0.10, normalize=True)
        except ValueError as error:
            failed.append(rel)
            print(f"BŁĄD {rel}: {error}")
            continue
        after = load_mesh(out)  # kontrola: plik wczytuje się ponownie
        assert len(after.vertices) and len(after.faces), rel
        print(f"{rel:36s} V {len(before.vertices):6d} -> {len(after.vertices):5d}   "
              f"F {len(before.faces):6d} -> {len(after.faces):5d}   "
              f"({len(after.faces) / len(before.faces):.3f})")

    if failed:
        raise SystemExit(f"Nie udało się zdecymować: {failed}")


if __name__ == "__main__":
    main()
