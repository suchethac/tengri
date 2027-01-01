#!/usr/bin/env bash
# Convenience wrapper: download a tengri SSP grid by name.
# Usage: bash scripts/setup_ssp.sh <name> [dest]
# Names are the short keys from tengri.list_known_ssps().
# Examples:
#   bash scripts/setup_ssp.sh mist_c3k_hr_chabrier_wNE    # MIST + C3K HR, with nebular emission
#   bash scripts/setup_ssp.sh bc03_pdva_stelib_chabrier /scratch/ssp

set -euo pipefail

NAME="${1:?usage: bash scripts/setup_ssp.sh <name> [dest]; tengri.list_known_ssps() lists the names}"
DEST="${2:-${TENGRI_DATA_DIR:-data}}"

mkdir -p "$DEST"
exec python -c "import tengri; tengri.download_ssp(name='$NAME', dest='$DEST')"
