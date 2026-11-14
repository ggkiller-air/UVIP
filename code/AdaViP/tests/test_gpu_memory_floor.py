"""Resource bounds for the administrator-requested GPU memory floor."""

import pytest

from scripts.manifeel.gpu_memory_floor import CHUNK, HEADROOM, desired_chunks


@pytest.mark.parametrize("used_gib", [0, 9, 14, 17, 23, 46, 139])
def test_only_shortfall_is_reserved(used_gib):
    total = 140 * 1024 ** 3
    free = total - used_gib * 1024 ** 3
    count = desired_chunks(total, free, 0, .16)
    assert count >= 0
    assert count * CHUNK <= max(0, free - HEADROOM)
    if used_gib >= 22.4:
        assert count == 0
    else:
        assert .16 <= (total - free + count * CHUNK) / total < .162


def test_existing_buffer_is_not_counted_as_training_memory():
    total = 140 * 1024 ** 3
    held = 14 * 1024 ** 3
    free = total - 9 * 1024 ** 3 - held
    assert desired_chunks(total, free, held, .16) == desired_chunks(total, free + held, 0, .16)


def test_release_on_training_growth():
    total = 140 * 1024 ** 3
    held = 14 * 1024 ** 3
    assert desired_chunks(total, 4 * 1024 ** 3, held, .16) == 0
