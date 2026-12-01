import pytest

from skinlesion.data import make_smoke_dataset


@pytest.fixture(scope="session")
def smoke_data(tmp_path_factory):
    root = tmp_path_factory.mktemp("smoke")
    csv_path, image_dir = make_smoke_dataset(root, lesions_per_class=8, images_per_lesion=2)
    return csv_path, image_dir
