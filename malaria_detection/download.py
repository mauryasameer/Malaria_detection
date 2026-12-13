import argparse
import logging
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile


DATASET_URL = "https://data.lhncbc.nlm.nih.gov/public/Malaria/cell_images.zip"
CELL_CLASSES = ("Parasitized", "Uninfected")
logger = logging.getLogger(__name__)


def _has_cell_images(data_dir: Path) -> bool:
    return all(
        any(image.is_file() for image in (data_dir / class_name).glob("*.png"))
        for class_name in CELL_CLASSES
    )


def _extract_cell_images(archive: ZipFile, data_dir: Path) -> None:
    for member in archive.infolist():
        parts = member.filename.split("/")
        if (
            len(parts) != 3
            or parts[0] != "cell_images"
            or parts[1] not in CELL_CLASSES
            or not parts[2].endswith(".png")
            or "\\" in parts[2]
        ):
            continue

        image_path = data_dir / parts[1] / parts[2]
        image_path.parent.mkdir(parents=True, exist_ok=True)
        with archive.open(member) as source, image_path.open("wb") as image:
            shutil.copyfileobj(source, image)

    if not _has_cell_images(data_dir):
        raise ValueError("The NIH archive must contain PNGs in both Parasitized and Uninfected")


def download_dataset(data_dir: Path) -> None:
    if _has_cell_images(data_dir):
        logger.info("Dataset already exists at %s", data_dir)
        return
    if data_dir.exists() and (not data_dir.is_dir() or any(data_dir.iterdir())):
        raise FileExistsError(f"Choose an empty dataset destination. {data_dir} is already in use.")

    data_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".malaria-download-", dir=data_dir.parent) as temp_dir:
        archive_path = Path(temp_dir) / "cell_images.zip"
        extracted_dir = Path(temp_dir) / "cell_images"

        logger.info("Downloading NIH Malaria Cell Images from %s", DATASET_URL)
        with urlopen(DATASET_URL, timeout=60) as response, archive_path.open("wb") as destination:
            shutil.copyfileobj(response, destination)

        logger.info("Extracting the dataset to %s", data_dir)
        with ZipFile(archive_path) as archive:
            _extract_cell_images(archive, extracted_dir)
        extracted_dir.rename(data_dir)

    logger.info("Dataset ready at %s", data_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download the NIH Malaria Cell Images dataset")
    parser.add_argument("--data-dir", type=Path, required=True, help="Dataset destination")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    download_dataset(args.data_dir)
