# SPDX-License-Identifier: BSD-3-Clause
"""``python -m tengri``: the same parser as the ``tengri`` console script."""

import sys

from tengri.cli import main

if __name__ == "__main__":
    sys.exit(main())
