import subprocess
import sys
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import pytest

from malaria_detection.download import _extract_cell_images


def test_extracts_images_into_class_directories(tmp_path: Path) -> None:
    with BytesIO() as data:
        with ZipFile(data, "w") as archive:
            archive.writestr("cell_images/Parasitized/infected.png", b"infected")
            archive.writestr("cell_images/Uninfected/healthy.png", b"healthy")
            archive.writestr("cell_images/Uninfected/Thumbs.db", b"metadata")
            archive.writestr("cell_images/Uninfected/../outside.png", b"outside")

        data_dir = tmp_path / "dataset"
        with ZipFile(data) as archive:
            _extract_cell_images(archive, data_dir)

    assert {
        path.relative_to(tmp_path).as_posix(): path.read_bytes()
        for path in tmp_path.rglob("*")
        if path.is_file()
    } == {
        "dataset/Parasitized/infected.png": b"infected",
        "dataset/Uninfected/healthy.png": b"healthy",
    }


def test_rejects_archive_missing_a_class(tmp_path: Path) -> None:
    with BytesIO() as data:
        with ZipFile(data, "w") as archive:
            archive.writestr("cell_images/Parasitized/infected.png", b"infected")

        with ZipFile(data) as archive, pytest.raises(ValueError, match="Uninfected"):
            _extract_cell_images(archive, tmp_path)


def test_download_module_reuses_existing_dataset(tmp_path: Path) -> None:
    data_dir = tmp_path / "data" / "cell_images"
    infected_image = data_dir / "Parasitized" / "infected.png"
    healthy_image = data_dir / "Uninfected" / "healthy.png"
    infected_image.parent.mkdir(parents=True)
    healthy_image.parent.mkdir()
    infected_image.write_bytes(b"infected")
    healthy_image.write_bytes(b"healthy")

    result = subprocess.run(
        [sys.executable, "-m", "malaria_detection.download", "--data-dir", str(data_dir)],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        timeout=10,
        check=True,
    )

    assert "already exists" in result.stderr
    assert infected_image.read_bytes() == b"infected"
    assert healthy_image.read_bytes() == b"healthy"
