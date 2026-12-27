from pathlib import Path
import zipfile
import requests

URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
DATA_DIR = Path(__file__).parent / "data"


def main():
    DATA_DIR.mkdir(exist_ok=True)
    archive = DATA_DIR / "ml-latest-small.zip"
    extracted = DATA_DIR / "ml-latest-small"

    if not (extracted / "movies.csv").exists() or not (extracted / "ratings.csv").exists():
        if not archive.exists():
            print("Downloading MovieLens ml-latest-small...")
            try:
                response = requests.get(URL, timeout=60)
                response.raise_for_status()
                archive.write_bytes(response.content)
            except requests.RequestException as exc:
                raise SystemExit(
                    f"Could not download MovieLens. Check your internet connection and try again.\n"
                    f"Download URL: {URL}\nDetails: {exc}"
                ) from exc

        try:
            with zipfile.ZipFile(archive) as zf:
                bad_file = zf.testzip()
                if bad_file:
                    raise zipfile.BadZipFile(f"Corrupt file in archive: {bad_file}")
                zf.extractall(DATA_DIR)
        except (zipfile.BadZipFile, OSError) as exc:
            archive.unlink(missing_ok=True)
            raise SystemExit(f"MovieLens archive is invalid. Delete it and retry. Details: {exc}") from exc

    if not (extracted / "movies.csv").exists() or not (extracted / "ratings.csv").exists():
        raise SystemExit("Dataset extraction did not produce movies.csv and ratings.csv.")
    print(f"Dataset ready: {extracted}")


if __name__ == "__main__":
    main()
