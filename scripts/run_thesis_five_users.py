"""Run the fixed five-user, thirty-query comparison protocol."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.run_thesis_reduced import main  # noqa: E402


if __name__ == "__main__":
    main(default_profile="five-users")
