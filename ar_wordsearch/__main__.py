import argparse

from .app import run


def main():
    parser = argparse.ArgumentParser(prog="ar_wordsearch")
    parser.add_argument("--source", default="0", help="camera index, video file or image folder")
    parser.add_argument("--words", required=True)
    parser.add_argument("--mirror", action="store_true")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    run(args.source, args.words, args.mirror, args.debug)


if __name__ == "__main__":
    main()
