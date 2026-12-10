"""tools/compare_mosaics.py on tiny synthetic pyramid OME-TIFFs."""

import pathlib
import sys

import numpy as np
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
