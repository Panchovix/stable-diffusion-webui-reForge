import argparse


def preload(parser):
    parser.add_argument(
        "--controlnet-loglevel",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Set the log level (DEBUG, INFO, WARNING, ERROR, CRITICAL)",
    )
    parser.add_argument(
        "--controlnet-tracemalloc",
        action="store_true",
        help="Enable memory tracing.",
        default=None,
    )
    # folder for the image and the mask the preprocessor of each unit gets, as PNG
    parser.add_argument("--dump-controlnet", type=str, default=None, help=argparse.SUPPRESS)
