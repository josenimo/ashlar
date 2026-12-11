import warnings
import sys
import traceback
import re
import argparse
import pathlib
import blessed
from .. import __version__ as VERSION
from .. import reg
from ..parallel import TilePool
from ..reg import PlateReader, BioformatsReader
from ..filepattern import FilePatternReader
from ..fileseries import FileSeriesReader
from ..report import generate_report
from ..qc import summarize, write_qc
from ..zen import ZenReader


def main(argv=sys.argv):

    parser = argparse.ArgumentParser(
        description='Stitch and align multi-tile cyclic microscope images',
        formatter_class=HelpFormatter,
    )
    parser.add_argument(
        'filepaths', metavar='FILE', nargs='+',
        help='Image file(s) to be processed, one per cycle',
    )
    parser.add_argument(
        '-o', '--output', dest='output', default='ashlar_output.ome.tif',
        metavar='PATH',
        help=("Output file. If PATH ends in .ome.tif a pyramidal OME-TIFF will"
              " be written. If PATH ends in just .tif and includes {cycle} and"
              " {channel} placeholders, a series of single-channel plain TIFF"
              " files will be written. If PATH starts with a relative or"
              " absolute path to another directory, that directory must already"
              " exist."),
    )
    parser.add_argument(
        '-c', '--align-channel', dest='align_channel', type=int,
        default='0', metavar='CHANNEL',
        help=('Reference channel number for image alignment. Numbering starts'
              ' at 0; negative values count from the last channel of each'
              ' cycle.'),
    )
    parser.add_argument(
        '--flip-x', default=False, action='store_true',
        help='Flip tile positions left-to-right',
    )
    parser.add_argument(
        '--flip-y', default=False, action='store_true',
        help='Flip tile positions top-to-bottom',
    )
    parser.add_argument(
        '--flip-mosaic-x', default=False, action='store_true',
        help='Flip output image left-to-right',
    )
    parser.add_argument(
        '--flip-mosaic-y', default=False, action='store_true',
        help='Flip output image top-to-bottom',
    )
    parser.add_argument(
        '--output-channels', nargs='+', type=int, metavar='CHANNEL',
        help=('Output only specified channels for each cycle. Numbering starts'
              ' at 0. (default: all channels)'),
    )
    parser.add_argument(
        '-m', '--maximum-shift', type=float, default=15, metavar='SHIFT',
        help='Maximum allowed per-tile corrective shift in microns',
    )
    parser.add_argument(
        "--stitch-alpha", type=float, default=0.01, metavar="ALPHA",
        help="Significance level for permutation testing during alignment error"
        " quantification. Larger values include more tile pairs in the spanning"
        " tree at the cost of increased false positives."
    )
    parser.add_argument(
        "--maximum-error", type=float, default=None, help=argparse.SUPPRESS,
    )
    parser.add_argument(
        '--filter-sigma', type=float, default=0, metavar='SIGMA',
        help=('Filter images before alignment using a Gaussian kernel with s.d.'
              ' of SIGMA pixels (default: no filtering)'),
    )
    parser.add_argument(
        '-f', '--filename-format', dest='filename_format',
        default='cycle_{cycle}_channel_{channel}.tif', help=argparse.SUPPRESS,
    )
    parser.add_argument(
        '--pyramid', default=False, action='store_true', help=argparse.SUPPRESS
    )
    parser.add_argument(
        '--tile-size', type=int, default=1024, metavar='PIXELS',
        help='Pyramid tile size for OME-TIFF output',
    )
    parser.add_argument(
        '--ffp', metavar='FILE', nargs='+',
        help=("Perform flat field illumination correction using the given"
              " profile image. Specify one common file for all cycles or one"
              " file for every cycle. Channel counts must match input files."
              " (default: no flat field correction)"),
    )
    parser.add_argument(
        '--dfp', metavar='FILE', nargs='+',
        help=("Perform dark field illumination correction using the given"
              " profile image. Specify one common file for all cycles or one"
              " file for every cycle. Channel counts must match input files."
              " (default: no dark field correction)"),
    )
    parser.add_argument(
        "--barrel-correction", type=float, default=0, help=argparse.SUPPRESS
    )
    parser.add_argument(
        '--plates', default=False, action='store_true',
        help='Enable plate mode for HTS data',
    )
    parser.add_argument(
        '--jobs', type=positive_int, default=1, metavar='N',
        help=('Number of worker processes. Output is identical for every N.'
              ' Applies to single-well pyramidal OME-TIFF output only;'
              ' otherwise runs serially.'),
    )
    parser.add_argument(
        '--fixed-uuid', default=False, action='store_true',
        help=('Derive the OME UUID from the output file name instead of'
              ' randomly, so identical inputs give identical files.'
              ' Pyramidal OME-TIFF output only.'),
    )
    parser.add_argument(
        "--report", metavar="FILE", type=str_file_pdf,
        help=("Generate quality control report in FILE in PDF format. FILE"
              " must end in .pdf (default: no report)"),
    )
    parser.add_argument(
        "--qc-output", metavar="DIR", type=pathlib.Path,
        help=("Write machine-readable stitching and registration QC (JSON,"
              " CSV and JPEG files) into DIR, creating it if needed. In plate"
              " mode one subdirectory per well is written. (default: no QC"
              " output)"),
    )
    parser.add_argument(
        '-q', '--quiet', dest='quiet', default=False,
        action='store_true', help='Suppress progress display',
    )
    parser.add_argument(
        '--version', action='version', version=f"ashlar {VERSION}"
    )
    args = parser.parse_args(argv[1:])

    configure_terminal()
    configure_warning_format()

    filepaths = args.filepaths

    output_path = pathlib.Path(args.output)
    op_tiff = bool(re.search(r"\.tiff?$", output_path.name, re.IGNORECASE))
    ff_default = args.filename_format == parser.get_default("filename_format")
    if op_tiff and ff_default:
        # Standard usage: -o includes a .tif filename, -f not included.
        args.filename_format = output_path.name
        output_path = output_path.parent
    else:
        # Old, deprecated usage: -o is a directory and/or -f was specified.
        if ff_default:
            warnings.warn(
                "The output path must include a filename with a .tif or .tiff"
                " suffix. Specifying only a directory path with -o/--output has"
                " been deprecated and will be disabled in a future version. See"
                " the -o documentation for details.",
                reg.Warning,
            )
        else:
            warnings.warn(
                "The -f/--filename-format argument has been deprecated and its"
                " functionality merged into the -o argument. See the -o"
                " documentation for details.",
                reg.Warning,
            )
        if op_tiff and not output_path.is_dir():
            # Checking is_dir() avoids erroring out in the strange but legal
            # situation where output_path is a DIRECTORY that ends in .tif !
            print_error(
                "Filename may be appended to the output path specified by"
                " -o/--output, or specified separately with"
                " -f/--filename-format, but not both at the same time"
            )
            return 1
        if not re.search(r"\.tiff?$", args.filename_format, re.IGNORECASE):
            print_error(
                f"Filename format does not end in .tif: {args.filename_format}"
            )
            return 1
    if not output_path.is_dir():
        print_error(
            "Output location does not exist or is not a directory:"
            f" {output_path}"
        )
        return 1
    if re.search(r"\.ome\.tiff?$", args.filename_format, re.IGNORECASE):
        args.pyramid = True

    if args.tile_size != parser.get_default("tile_size") and not args.pyramid:
        print_error("--tile-size can only be used with OME-TIFF output")
        return 1

    if args.jobs > 1 and (args.plates or not args.pyramid):
        warnings.warn(
            "--jobs > 1 applies to single-well pyramidal OME-TIFF output only;"
            " running serially",
            reg.Warning,
        )
        args.jobs = 1

    qc_args = {
        k: (str(v) if isinstance(v, pathlib.Path) else v)
        for k, v in vars(args).items()
    }

    ffp_paths = args.ffp
    if ffp_paths:
        if len(ffp_paths) not in (0, 1, len(filepaths)):
            print_error(
                "Wrong number of flat-field profiles. Must be 1, or {}"
                " (number of input files)".format(len(filepaths))
            )
            return 1
        if len(ffp_paths) == 1:
            ffp_paths = ffp_paths * len(filepaths)

    dfp_paths = args.dfp
    if dfp_paths:
        if len(dfp_paths) not in (0, 1, len(filepaths)):
            print_error(
                "Wrong number of dark-field profiles. Must be 1, or {}"
                " (number of input files)".format(len(filepaths))
            )
            return 1
        if len(dfp_paths) == 1:
            dfp_paths = dfp_paths * len(filepaths)

    aligner_args = {}
    aligner_args['channel'] = args.align_channel
    aligner_args['verbose'] = not args.quiet
    aligner_args['max_shift'] = args.maximum_shift
    aligner_args["alpha"] = args.stitch_alpha
    aligner_args["max_error"] = args.maximum_error
    aligner_args['filter_sigma'] = args.filter_sigma

    mosaic_args = {}
    if args.output_channels:
        mosaic_args['channels'] = args.output_channels
    if args.pyramid:
        mosaic_args['tile_size'] = args.tile_size
    if args.quiet is False:
        mosaic_args['verbose'] = True
    mosaic_args['flip_mosaic_x'] = args.flip_mosaic_x
    mosaic_args['flip_mosaic_y'] = args.flip_mosaic_y

    try:
        if args.plates:
            return process_plates(
                filepaths, output_path, args.filename_format, args.flip_x,
                args.flip_y, ffp_paths, dfp_paths, args.barrel_correction,
                aligner_args, mosaic_args, args.pyramid, args.quiet,
                report_path=args.report, qc_path=args.qc_output,
                qc_args=qc_args, jobs=args.jobs, fixed_uuid=args.fixed_uuid,
            )
        else:
            mosaic_path_format = str(output_path / args.filename_format)
            return process_single(
                filepaths, mosaic_path_format, args.flip_x, args.flip_y,
                ffp_paths, dfp_paths, args.barrel_correction, aligner_args,
                mosaic_args, args.pyramid, args.report, args.quiet,
                qc_path=args.qc_output, qc_args=qc_args, jobs=args.jobs,
                fixed_uuid=args.fixed_uuid,
            )
    except ProcessingError as e:
        print_error(str(e))
        return 1


def process_single(
    filepaths, output_path_format, flip_x, flip_y, ffp_paths, dfp_paths,
    barrel_correction, aligner_args, mosaic_args, pyramid, report_path, quiet,
    plate_well=None, qc_path=None, qc_args=None, jobs=1, fixed_uuid=False
):

    mosaic_args = mosaic_args.copy()
    writer_args = {}
    if pyramid:
        writer_args["tile_size"] = mosaic_args.pop("tile_size", None)
        if fixed_uuid:
            # Base name only, so the UUID does not depend on the work directory.
            name = pathlib.Path(output_path_format).name
            writer_args["uuid"] = reg.fixed_uuid(name)
    mosaics = []
    if barrel_correction:
        mosaic_args["barrel_correction"] = barrel_correction

    with TilePool(jobs) as pool:
        if not quiet:
            print("Stitching and registering input images")
            print('Cycle 0:')
            print('    reading %s' % filepaths[0])
        reader = build_reader(filepaths[0], barrel_correction, plate_well=plate_well)
        process_axis_flip(reader, flip_x, flip_y)
        ea_args = aligner_args.copy()
        # Copy so plate mode passes the stitching-only args to every well.
        aligner_args = aligner_args.copy()
        for arg in ("alpha", "max_error"):
            aligner_args.pop(arg, None)
        # Skip thumbnail unless 2+ cycles, report or QC output is enabled.
        if len(filepaths) == 1 and report_path is None and qc_path is None:
            ea_args['do_make_thumbnail'] = False
        edge_aligner = reg.EdgeAligner(reader, pool=pool, **ea_args)
        edge_aligner.run()
        mshape = edge_aligner.mosaic_shape
        mosaic_args_final = mosaic_args.copy()
        if ffp_paths:
            mosaic_args_final['ffp_path'] = ffp_paths[0]
        if dfp_paths:
            mosaic_args_final['dfp_path'] = dfp_paths[0]
        mosaics.append(
            reg.Mosaic(edge_aligner, mshape, pool=pool, **mosaic_args_final)
        )

        for cycle, filepath in enumerate(filepaths[1:], 1):
            if not quiet:
                print('Cycle %d:' % cycle)
                print('    reading %s' % filepath)
            reader = build_reader(filepath, barrel_correction, plate_well=plate_well)
            process_axis_flip(reader, flip_x, flip_y)
            layer_aligner = reg.LayerAligner(
                reader, edge_aligner, pool=pool, **aligner_args
            )
            layer_aligner.run()
            mosaic_args_final = mosaic_args.copy()
            if ffp_paths:
                mosaic_args_final['ffp_path'] = ffp_paths[cycle]
            if dfp_paths:
                mosaic_args_final['dfp_path'] = dfp_paths[cycle]
            mosaics.append(
                reg.Mosaic(layer_aligner, mshape, pool=pool, **mosaic_args_final)
            )

        # Write QC before the (slow) mosaic so it survives a failed write.
        aligners = [m.aligner for m in mosaics]
        qc_kwargs = dict(
            filepaths=filepaths, args=qc_args, warnings=unique_warnings(),
        )
        # QC must never cost the mosaic: report a failure and carry on writing.
        summary = None
        if qc_path:
            if not quiet:
                print()
                print(f"Writing QC output to {qc_path}")
            try:
                summary = write_qc(qc_path, aligners, **qc_kwargs)
            except Exception:
                traceback.print_exc()
                print_error("QC output failed; continuing with the mosaic")
        if report_path:
            if not quiet:
                print(f"Writing QC report to {report_path}")
            try:
                generate_report(
                    report_path, aligners,
                    summary or summarize(aligners, **qc_kwargs),
                )
            except Exception:
                traceback.print_exc()
                print_error("QC report failed; continuing with the mosaic")

        # Disable reader caching to save memory during mosaicing and writing.
        if hasattr(edge_aligner.reader, "thumbnail"):
            edge_aligner.reader.reader.thumbnail = edge_aligner.reader.thumbnail
        edge_aligner.reader = edge_aligner.reader.reader

        if not quiet:
            print()
            print(f"Merging tiles and writing to {output_path_format}")
        writer_class = reg.PyramidWriter if pyramid else reg.TiffListWriter
        writer = writer_class(
            mosaics, output_path_format, verbose=not quiet, **writer_args
        )
        writer.run()

    return 0


def process_plates(
    filepaths, output_path, filename_format, flip_x, flip_y, ffp_paths,
    dfp_paths, barrel_correction, aligner_args, mosaic_args, pyramid, quiet,
    report_path=None, qc_path=None, qc_args=None, jobs=1, fixed_uuid=False
):

    temp_reader = build_reader(filepaths[0])
    metadata = temp_reader.metadata
    if metadata.num_plates == 0:
        # FIXME raise ProcessingError here instead?
        print("Dataset does not contain plate information.")
        return 1

    for p, plate_name in enumerate(metadata.plate_names):
        print("Plate {} ({})\n==========\n".format(p, plate_name))
        for w, well_name in enumerate(metadata.well_names[p]):
            print("Well {}\n-----".format(well_name))
            if len(metadata.plate_well_series[p][w]) > 0:
                plate_path = output_path / plate_name
                if pyramid:
                    out_file_path = plate_path / f"{well_name}_{filename_format}"
                else:
                    out_file_path = plate_path / well_name / filename_format
                out_file_path.parent.mkdir(parents=True, exist_ok=True)
                mosaic_path_format = str(out_file_path)
                well_report = None
                if report_path:
                    rp = pathlib.Path(report_path)
                    well_report = str(
                        rp.with_name(f"{plate_name}_{well_name}_{rp.name}")
                    )
                well_qc = None
                if qc_path:
                    well_qc = qc_path / f"{plate_name}_{well_name}"
                process_single(
                    filepaths, mosaic_path_format, flip_x, flip_y,
                    ffp_paths, dfp_paths, barrel_correction, aligner_args,
                    mosaic_args, pyramid, well_report, quiet,
                    plate_well=(p, w), qc_path=well_qc, qc_args=qc_args,
                    jobs=jobs, fixed_uuid=fixed_uuid,
                )
            else:
                print("Skipping -- No images found.")
            print()
        print()

    return 0


def process_axis_flip(reader, flip_x, flip_y):
    metadata = reader.metadata
    # Trigger lazy initialization.
    _ = metadata.positions
    sx = -1 if flip_x else 1
    sy = -1 if flip_y else 1
    metadata._positions *= [sy, sx]


readers = {
    'filepattern': FilePatternReader,
    'fileseries': FileSeriesReader,
    'bioformats': BioformatsReader,
    'zen': ZenReader,
}

# This is a short-term hack to provide a way to specify alternate reader
# classes and pass specific args to them.
def build_reader(path, barrel_correction=0, plate_well=None):
    # Default to BioformatsReader if name not specified.
    reader_class = BioformatsReader
    kwargs = {}
    match = re.match(
        r'(?P<reader>\w+)\|(?P<path>.*?)(\|(?P<kwargs>.*))?$', path
    )
    if match:
        path = match.group('path')
        reader_name = match.group('reader')
        reader_class = readers.get(reader_name)
        if reader_class is None:
            raise ProcessingError("Unknown reader: {}".format(reader_name))
        kwargs.update(parse_kwargs_string(match.group('kwargs')))
    if plate_well is not None:
        if not issubclass(reader_class, PlateReader):
            raise ProcessingError(
                "The %s reader does not support plate/well processing"
                % reader_class.__name__
            )
        kwargs.update(plate=plate_well[0], well=plate_well[1])
    reader = reader_class(path, **kwargs)
    if barrel_correction != 0:
        reader = reg.BarrelCorrectionReader(reader, barrel_correction)
    return reader


def parse_kwargs_string(string):
    kwargs = {}
    if string is not None:
        for piece in string.split('|'):
            name, value = piece.split('=')
            # Optimistically parse as float.
            try:
                value = float(value)
            except ValueError:
                pass
            kwargs[name] = value
    return kwargs


def configure_terminal():
    global terminal
    terminal = blessed.Terminal()


def print_error(message):
    print(terminal.bright_red("ERROR:"), message)


def warning_formatter(message, category, filename, lineno, line=None):
    if issubclass(category, reg.Warning):
        return terminal.bright_yellow("WARNING:") + f" {message}\n"
    else:
        return _old_formatwarning(message, category, filename, lineno, line)


# Data warnings seen during this run, written to the QC output.
captured_warnings = []


def configure_warning_format():
    global _old_formatwarning, _old_showwarning
    _old_formatwarning = warnings.formatwarning
    warnings.formatwarning = warning_formatter
    _old_showwarning = warnings.showwarning
    warnings.showwarning = record_warning


def unique_warnings():
    """Captured warning texts, repeats folded into one line with a count."""
    counts = {}
    for w in captured_warnings:
        counts[str(w.message)] = counts.get(str(w.message), 0) + 1
    return [m if n == 1 else f"{m} (x{n})" for m, n in counts.items()]


def record_warning(message, category, filename, lineno, file=None, line=None):
    if issubclass(category, reg.Warning):
        captured_warnings.append(warnings.WarningMessage(
            message, category, filename, lineno, file, line
        ))
    _old_showwarning(message, category, filename, lineno, file, line)


class HelpFormatter(argparse.HelpFormatter):
    """Help message formatter which adds default values to argument help.

    Based on argparse.ArgumentDefaultsHelpFormatter.
    """

    def _get_help_string(self, action):
        help = action.help
        if isinstance(action, (argparse._HelpAction, argparse._VersionAction)):
            help = help.capitalize()
        elif (
            not isinstance(action, argparse._StoreTrueAction)
            and "%(default)" not in help
            and "(default:" not in help
            and action.default is not argparse.SUPPRESS
        ):
            defaulting_nargs = [argparse.OPTIONAL, argparse.ZERO_OR_MORE]
            if action.option_strings or action.nargs in defaulting_nargs:
                help += " (default: %(default)s)"
        return help


def positive_int(v):
    n = int(v)
    if n < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1: '{v}'")
    return n


def str_file_pdf(v):
    if not re.search(r"\.pdf$", v):
        raise argparse.ArgumentTypeError(f"path does not end in .pdf: '{v}'")
    return v


class ProcessingError(RuntimeError):
    pass


if __name__ == '__main__':
    sys.exit(main())
