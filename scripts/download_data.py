"""Download the Home Credit Default Risk application_train.csv dataset."""

from pathlib import Path
import urllib.request

URL = "https://huggingface.co/cantalapiedra/poc_scoring_fair/resolve/main/application_train.csv"
DEST = Path(__file__).resolve().parents[1] / "data" / "application_train.csv"


def main() -> None:
    DEST.parent.mkdir(parents=True, exist_ok=True)
    if DEST.exists() and DEST.stat().st_size > 100_000_000:
        print(f"Dataset already present at {DEST} ({DEST.stat().st_size / 1e6:.1f} MB)")
        return
    print(f"Downloading Home Credit application_train.csv to {DEST}...")
    urllib.request.urlretrieve(URL, DEST)
    print(f"Done! ({DEST.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
