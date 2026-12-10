"""tools/compare_mosaics.py on tiny synthetic pyramid OME-TIFFs."""

import pathlib
import sys

import numpy as np
import scipy.ndimage
import tifffile

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "tools"))
import compare_mosaics  # noqa: E402


def write_pyramid(path, data):
    # 64-px tiles on 600 px make 3 x 3 blocks, so block margins are exercised.
    with tifffile.TiffWriter(path, ome=True, bigtiff=True) as tif:
        tif.write(data, subifds=1, tile=(64, 64), metadata={"axes": "CYX"})
        tif.write(data[:, ::2, ::2], subfiletype=1, tile=(64, 64))


def make_data():
    rng = np.random.default_rng(0)
    return rng.integers(100, 5000, size=(2, 600, 600), dtype=np.uint16)


def test_identical_files_pass(tmp_path, capsys):
    data = make_data()
    write_pyramid(tmp_path / "a.ome.tif", data)
    write_pyramid(tmp_path / "b.ome.tif", data)
    for level in (0, 1):
        argv = [str(tmp_path / "a.ome.tif"), str(tmp_path / "b.ome.tif"), "--level", str(level)]
        assert compare_mosaics.main(argv) == 0
        rows = capsys.readouterr().out.splitlines()[1:3]
        assert [row.split("\t")[1:] for row in rows] == [["1.000000", "1.000000", "0"]] * 2
    (tmp_path / "a.csv").write_text("cycle,tile,y,x,angle\n0,0,1.5,2.5,\n")
    (tmp_path / "b.csv").write_text("cycle,tile,y,x,angle\n0,0,1.5,2.6,\n")
    argv += ["--tiles", str(tmp_path / "a.csv"), str(tmp_path / "b.csv")]
    assert compare_mosaics.main(argv) == 1
    assert capsys.readouterr().out.splitlines()[-1] == "positions_identical\tfalse"


def test_shifted_channel_fails(tmp_path, capsys):
    data = make_data()
    write_pyramid(tmp_path / "a.ome.tif", data)
    data[1] = np.roll(data[1], 2, axis=1)
    write_pyramid(tmp_path / "b.ome.tif", data)
    tiles = tmp_path / "tiles.csv"
    tiles.write_text("cycle,tile,y,x,angle\n0,0,1.5,2.5,\n")
    argv = [str(tmp_path / "a.ome.tif"), str(tmp_path / "b.ome.tif"),
            "--tiles", str(tiles), str(tiles)]
    assert compare_mosaics.main(argv) == 1
    out = capsys.readouterr().out.splitlines()
    assert out[1].split("\t")[1:] == ["1.000000", "1.000000", "0"]
    assert float(out[2].split("\t")[1]) < 0.99
    assert out[-1] == "positions_identical\ttrue"


def test_matches_whole_image_numpy(tmp_path):
    # Smooth field, zero regions in both, 48-px tiles that divide neither 333 nor 517.
    rng = np.random.default_rng(1)
    field = scipy.ndimage.gaussian_filter(rng.normal(size=(2, 333, 517)), (0, 4, 4))
    a = 1000 + (field - field.min()) / np.ptp(field) * 30000
    # Pixel noise makes a too-small margin visible at block edges.
    a = (a + rng.normal(0, 1000, a.shape)).clip(1, 65535).astype(np.uint16)
    b = scipy.ndimage.shift(a.astype(float), (0, 0.3, -0.4), mode="nearest")
    b = np.clip(b + rng.normal(0, 50, b.shape), 1, 65535).round().astype(np.uint16)
    a[:, :40, :100] = 0
    b[:, 20:90, 450:] = 0
    b[:, 200:, :30] = 0
    for path, data in (("a.ome.tif", a), ("b.ome.tif", b)):
        with tifffile.TiffWriter(tmp_path / path, ome=True) as tif:
            tif.write(data, tile=(48, 48), metadata={"axes": "CYX"})
    with tifffile.TiffFile(tmp_path / "a.ome.tif") as ta, \
            tifffile.TiffFile(tmp_path / "b.ome.tif") as tb:
        za = compare_mosaics.open_level(ta, 0)
        zb = compare_mosaics.open_level(tb, 0)
        for c in range(2):
            r, r_blur, max_diff = compare_mosaics.compare_channel(za, zb, c)
            x, y = a[c].astype(float), b[c].astype(float)
            mask = (x != 0) & (y != 0)
            bx = scipy.ndimage.gaussian_filter(x, 1, mode="nearest")
            by = scipy.ndimage.gaussian_filter(y, 1, mode="nearest")
            assert 0.9 < r < 0.99999
            assert abs(r - np.corrcoef(x[mask], y[mask])[0, 1]) < 1e-9
            assert abs(r_blur - np.corrcoef(bx[mask], by[mask])[0, 1]) < 1e-9
            assert max_diff == np.abs(x - y).max()


def test_exact_fails_on_one_grey_level(tmp_path, capsys):
    data = make_data()
    write_pyramid(tmp_path / "a.ome.tif", data)
    write_pyramid(tmp_path / "b.ome.tif", data)
    same = [str(tmp_path / "a.ome.tif"), str(tmp_path / "b.ome.tif")]
    assert compare_mosaics.main(same + ["--exact"]) == 0
    data[1, 300, 300] += 1
    write_pyramid(tmp_path / "c.ome.tif", data)
    diff = [str(tmp_path / "a.ome.tif"), str(tmp_path / "c.ome.tif")]
    assert compare_mosaics.main(diff) == 0
    capsys.readouterr()
    assert compare_mosaics.main(diff + ["--exact"]) == 1
    assert "exact_mismatch\t1" in capsys.readouterr().out.splitlines()
