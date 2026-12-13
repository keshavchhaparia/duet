import io

from PIL import Image

from duet.images import image_ids_in, prepare_photo


def test_photo_is_downscaled_jpeg():
    buf = io.BytesIO()
    Image.new("RGBA", (4000, 3000), (200, 10, 10, 255)).save(buf, format="PNG")
    jpeg, size = prepare_photo(buf.getvalue(), max_side=1280)
    assert size == (1280, 960)
    assert jpeg[:2] == b"\xff\xd8"


def test_image_ids_are_the_file_names_a_passage_refers_to():
    text = "Clean it. ![The filter](images/filter-slot.svg) Then ![dial](images/dial.png)"
    assert image_ids_in(text) == ["filter-slot", "dial"]
