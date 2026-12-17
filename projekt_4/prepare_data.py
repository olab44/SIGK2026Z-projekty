from data import check_dataset, decimate, download, inspect_raw, normalize, quality, split, stats

STEPS = (download, inspect_raw, split, decimate, normalize, quality, stats, check_dataset)

if __name__ == "__main__":
    for step in STEPS:
        print(f"\n=== {step.__name__} ===")
        step.main()
