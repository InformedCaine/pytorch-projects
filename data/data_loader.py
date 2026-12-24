from pathlib import Path
from argparse import ArgumentParser
import shutil
import ssl
import zipfile
import urllib.request
import os

DATA_FOLDER = Path(__file__).parent

def movie_lens():
    folder_path = DATA_FOLDER / "neural_recommender"
    folder_path.mkdir(parents=True, exist_ok=True)

    url = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
    filename = "ml-latest-small.zip"
    destination = folder_path / filename

    context = ssl.create_default_context()
    context.check_hostname = False
    context.verify_mode = ssl.CERT_NONE

    with urllib.request.urlopen(url, context=context) as response:
        with destination.open("wb") as output:
            shutil.copyfileobj(response, output)

    with zipfile.ZipFile(destination, "r") as zip_ref:
        zip_ref.extractall(folder_path)
    
    os.remove(destination)


DATA_LOADERS = {
    "movie_lens": movie_lens
}

def main(dataset: str):
    loader = DATA_LOADERS.get(dataset)
    if loader:
        loader()
    else:
        raise ValueError(f'Dataset: {dataset} not in available dataloaders')


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument('--dataset', '--ds', '--data')
    args = parser.parse_args()

    main(args.dataset)

