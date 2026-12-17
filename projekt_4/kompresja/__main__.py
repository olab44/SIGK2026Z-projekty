"""Trening, test na zbiorze ModelNet10_small oraz kodowanie pojedynczych siatek."""

import argparse
from pathlib import Path

import torch

from .candidate import RATIOS, encode_mesh, load_net, topology
from .check_views import checked
from .decode import decode, load_decoder
from .encode import normalize


def train(all_models):
    from .dataset import new_run, prepare
    from .training import EXTRAS, train_adaptive, train_b, train_c

    prepare()
    run = new_run()
    print("Katalog treningu", run, flush=True)
    if all_models:
        train_adaptive(run)
        train_b(run)
    for variant in EXTRAS if all_models else ("multi",):
        train_c(run, variant)


def test(run, full):
    from .dataset import prepare
    from .experiments import compare

    prepare()
    print(compare(run, full=full).to_string())


def encode(args):
    model = load_net(args.run / "c/multi.pt")
    original = normalize(args.source)
    if args.check:
        blob, _ = checked(original, model, args.percent)
    else:
        graph = topology(original, args.percent)
        blob, _ = encode_mesh(original, graph, model, args.percent)
    return blob


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train", help="Trenuj model C na czterech poziomach.")
    training.add_argument("--all", action="store_true", help="Trenuj wszystkie dziewięć sieci.")
    evaluation = commands.add_parser("test", help="Porównaj model C przy 10%% ścian z QEM.")
    evaluation.add_argument(
        "--all", action="store_true", help="Porównaj 26 ustawień po train --all."
    )
    encoder = commands.add_parser("encode", help="Zakoduj oryginalną siatkę OFF do pliku NMC.")
    decoder = commands.add_parser("decode", help="Odtwórz znormalizowaną siatkę OFF z pliku NMC.")
    for command in (evaluation, encoder):
        command.add_argument("--run", type=Path, required=True, help="Katalog wybranego treningu.")
    for command in (encoder, decoder):
        command.add_argument("source", type=Path, help="Plik wejściowy.")
        command.add_argument("output", type=Path, help="Nowy plik wynikowy.")
    encoder.add_argument(
        "--percent",
        choices=RATIOS,
        default=10,
        type=int,
        help="Procent zachowanych ścian (domyślnie 10).",
    )
    encoder.add_argument("--check", action="store_true", help="Włącz kontrolę widoków.")
    decoder.add_argument(
        "--weights",
        type=Path,
        required=True,
        help="Plik c/multi_decoder.pt z treningu użytego przy kodowaniu.",
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.command == "train":
        train(args.all)
    elif args.command == "test":
        test(args.run, args.all)
    else:
        if args.output.exists():
            parser.error(f"Plik docelowy już istnieje. Wybierz inną ścieżkę niż {args.output}.")
        if args.command == "encode":
            result = encode(args)
        else:
            mesh = decode(args.source.read_bytes(), load_decoder(args.weights))
            result = mesh.export(file_type="off").encode("ascii")
            print("Liczba ścian", len(mesh.faces))
        args.output.parent.mkdir(exist_ok=True, parents=True)
        with args.output.open("xb") as file:
            file.write(result)
        print(f"Zapisano {args.output} ({len(result)} B)")


if __name__ == "__main__":
    main()
