import pytest

from cre.levels import Cover, Nearest, make_policy

LV = (0.57, 0.8, 1.13, 1.6, 2.26, 3.2, 4.5, 6.4, 9.0, 12.8, 18.0)


def test_cover_is_finest_level_not_finer_than_preview():
    c = Cover(LV)
    assert c.choose(0.57) == 0.57
    assert c.choose(0.6) == 0.8          # nearest would say 0.57
    assert c.choose(1.0) == 1.13
    assert c.choose(30.0) == 18.0        # coarser than every level -> coarsest
    assert c.choose(0.1) == 0.57


def test_nearest_vs_cover_and_factory():
    assert Nearest(LV).choose(0.6) == 0.57
    assert isinstance(make_policy("cover", LV), Cover)
    with pytest.raises(ValueError):
        make_policy("both", LV)
